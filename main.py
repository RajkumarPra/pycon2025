import argparse
import json
import os
import logging
import re
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np
from dateutil import parser as date_parser
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


DEFAULT_TOP_K = 5
DEFAULT_ALPHA = 0.1
# weights: suitability, priority, capacity_term, fairness_penalty
DEFAULT_WEIGHTS = (0.6, 0.3, 0.1, 0.2)


HIGH_SEVERITY_TOKENS = [
    "down",
    "outage",
    "cannot login",
    "can't login",
    "authentication failed",
    "payment failed",
    "503",
    "502",
    "500",
    "service unavailable",
    "critical",
    "crash",
]
MEDIUM_SEVERITY_TOKENS = [
    "error",
    "timeout",
    "fail",
    "failed",
    "broken",
    "security",
    "unreachable",
]
LOW_SEVERITY_TOKENS = [
    "slow",
    "bug",
    "issue",
    "confusion",
    "request",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Intelligent Support Ticket Assignment (TF-IDF baseline)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="dataset.json",
        help="Path to input dataset JSON (agents and tickets)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output_result.json",
        help="Path to write output assignments JSON",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of candidate agents per ticket based on similarity (default: 5)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Aging factor (priority points per hour). Default 0.1",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=','.join(str(x) for x in DEFAULT_WEIGHTS),
        help=(
            "Comma-separated weights: suitability,priority,capacity_term,fairness_penalty. "
            "Default: 0.6,0.3,0.1,0.2"
        ),
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level: DEBUG, INFO, WARNING, ERROR (default: INFO)",
    )
    return parser.parse_args()


def parse_weights(weights_str: str) -> Tuple[float, float, float, float]:
    try:
        parts = [float(x.strip()) for x in weights_str.split(",")]
        if len(parts) != 4:
            raise ValueError
        return parts[0], parts[1], parts[2], parts[3]
    except Exception:
        return DEFAULT_WEIGHTS


def safe_lower(text: str) -> str:
    return (text or "").strip().lower()


def load_dataset(path: str) -> Tuple[List[Dict], List[Dict]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input dataset not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    agents = data.get("agents", [])
    tickets = data.get("tickets", [])
    if not isinstance(agents, list) or not isinstance(tickets, list):
        raise ValueError("Invalid dataset format: 'agents' and 'tickets' must be lists")
    return agents, tickets


def normalize_capacity(value) -> int:
    try:
        c = int(value)
    except Exception:
        c = 5
    if c <= 0:
        c = 5
    return c


def _synonyms_for_skill(base_skill_norm: str) -> List[str]:
    # Minimal synonym expansion to improve matching
    syn_map = {
        "active directory": ["ad", "sso", "ldap", "identity"],
        "microsoft 365": ["office 365", "m365", "o365", "outlook", "sharepoint", "onedrive"],
        "sharepoint online": ["sharepoint", "spol"],
        "powershell scripting": ["powershell", "ps"],
        "windows server 2022": ["windows server", "ws2022"],
        "network security": ["security", "ids", "ips", "firewall"],
        "database sql": ["sql", "database", "rdbms"],
        "firewall configuration": ["firewall", "ports", "rules"],
        "identity management": ["sso", "idp", "saml", "oauth"],
        "saas integrations": ["saas", "api", "integration"],
        "cloud aws": ["aws", "amazon web services", "ec2", "s3"],
        "cloud azure": ["azure", "microsoft azure", "app service"],
        "devops ci cd": ["devops", "ci", "cd", "pipeline", "jenkins", "github actions"],
        "kubernetes docker": ["kubernetes", "k8s", "docker", "containers"],
        "python scripting": ["python"],
        "mac os": ["macos", "mac", "osx"],
        "printer troubleshooting": ["printer", "printing", "queue"],
        "laptop repair": ["laptop", "hardware", "repair"],
        "network cabling": ["cabling", "ethernet", "cable"],
        "voice voip": ["voip", "sip", "phone"],
        "network monitoring": ["monitoring", "snmp"],
        "switch configuration": ["switch", "vlan", "trunk"],
        "routing protocols": ["routing", "bgp", "ospf"],
        "cisco ios": ["cisco", "ios"],
        "endpoint security": ["endpoint", "antivirus", "malware", "edr"],
        "antivirus malware": ["antivirus", "malware", "virus"],
        "phishing analysis": ["phishing", "email", "spear phishing"],
        "security audits": ["audit", "compliance"],
        "siem logging": ["siem", "logging", "log"],
        "etl processes": ["etl", "extract transform load"],
        "data warehousing": ["data warehouse", "dwh"],
        "powerbi tableau": ["powerbi", "tableau", "bi"],
        "api troubleshooting": ["api", "rest", "json"],
        "web server apache nginx": ["apache", "nginx", "web server"],
        "dns configuration": ["dns"],
        "ssl certificates": ["ssl", "tls", "certificate"],
    }
    return syn_map.get(base_skill_norm, [])


def build_agent_corpus(
    agents: List[Dict],
) -> Tuple[
    List[str],
    List[str],
    List[List[str]],
    np.ndarray,
    List[str],
    List[Dict[str, str]],
    List[Dict[str, int]],
    np.ndarray,
]:
    agent_ids: List[str] = []
    agent_docs: List[str] = []
    agent_skills_lower: List[List[str]] = []
    capacities: List[int] = []
    agent_names: List[str] = []
    agent_skill_name_maps: List[Dict[str, str]] = []  # norm -> original
    agent_skill_level_maps: List[Dict[str, int]] = []  # norm -> level
    initial_loads: List[float] = []

    for agent in agents:
        # Map fields from dataset.json
        agent_id = str(agent.get("agent_id") or agent.get("id") or "").strip() or "unknown"
        name = str(agent.get("name") or "").strip()
        skills_raw = agent.get("skills", {}) or {}

        skill_name_map: Dict[str, str] = {}
        skill_level_map: Dict[str, int] = {}
        skills_norm_list: List[str] = []
        if isinstance(skills_raw, dict):
            for k, v in skills_raw.items():
                original = str(k)
                norm = safe_lower(original).replace("_", " ")
                skills_norm_list.append(norm)
                skill_name_map[norm] = original
                try:
                    skill_level_map[norm] = int(v)
                except Exception:
                    skill_level_map[norm] = 1
        elif isinstance(skills_raw, list):
            for k in skills_raw:
                original = str(k)
                norm = safe_lower(original).replace("_", " ")
                skills_norm_list.append(norm)
                skill_name_map[norm] = original
                skill_level_map[norm] = 1

        # Compose agent document from skills + synonyms + optional metadata
        doc_parts: List[str] = []
        for norm in skills_norm_list:
            doc_parts.append(norm)
            doc_parts.extend(_synonyms_for_skill(norm))
        if name:
            doc_parts.append(safe_lower(name))

        agent_ids.append(agent_id)
        agent_names.append(name)
        agent_docs.append(" ".join(doc_parts).strip())
        agent_skills_lower.append(skills_norm_list)
        capacities.append(normalize_capacity(agent.get("capacity", 5)))
        agent_skill_name_maps.append(skill_name_map)
        agent_skill_level_maps.append(skill_level_map)
        # Use dataset current_load to initialize assigned counts (fairness)
        try:
            initial_loads.append(float(agent.get("current_load", 0) or 0))
        except Exception:
            initial_loads.append(0.0)

    return (
        agent_ids,
        agent_docs,
        agent_skills_lower,
        np.asarray(capacities, dtype=float),
        agent_names,
        agent_skill_name_maps,
        agent_skill_level_maps,
        np.asarray(initial_loads, dtype=float),
    )


def parse_age_hours(created_at_or_epoch) -> float:
    if created_at_or_epoch in (None, ""):
        return 0.0
    # Accept ISO string or unix epoch seconds
    try:
        if isinstance(created_at_or_epoch, (int, float)):
            dt = datetime.fromtimestamp(float(created_at_or_epoch), tz=timezone.utc)
        else:
            dt = date_parser.parse(str(created_at_or_epoch))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        delta = (now - dt).total_seconds() / 3600.0
        return max(0.0, float(delta))
    except Exception:
        return 0.0


def detect_severity(description_lower: str) -> Tuple[int, str]:
    text = description_lower
    # Priority: High > Medium > Low
    for token in HIGH_SEVERITY_TOKENS:
        if token in text:
            return 3, token
    for token in MEDIUM_SEVERITY_TOKENS:
        if token in text:
            return 2, token
    for token in LOW_SEVERITY_TOKENS:
        if token in text:
            return 1, token
    return 0, ""


def build_ticket_texts_and_priority(
    tickets: List[Dict], alpha: float
) -> Tuple[List[str], List[str], np.ndarray, List[str], np.ndarray, List[str]]:
    ticket_ids: List[str] = []
    ticket_texts: List[str] = []
    p_hat: List[float] = []
    severity_labels: List[str] = []
    ages: List[float] = []

    ticket_titles: List[str] = []
    for t in tickets:
        # Map fields from dataset.json
        tid = str(t.get("ticket_id") or t.get("id") or "").strip() or "unknown"
        title_lower = safe_lower(t.get("title", ""))
        desc_lower = safe_lower(t.get("description", ""))
        # Include title in text to improve matching
        desc_lower_full = (title_lower + " " + desc_lower).strip().replace("_", " ")
        # Accept epoch seconds in creation_timestamp
        age_hours = parse_age_hours(t.get("creation_timestamp") or t.get("created_at", ""))
        severity_points, token_label = detect_severity(desc_lower)

        p_prime = float(severity_points) + float(alpha) * float(age_hours)
        p_prime = min(10.0, p_prime)
        p_hat.append(p_prime / 10.0)

        ticket_ids.append(tid)
        ticket_texts.append(desc_lower_full)
        severity_labels.append(token_label or "none")
        ages.append(age_hours)
        ticket_titles.append((t.get("title") or "").strip())
    return (
        ticket_ids,
        ticket_texts,
        np.asarray(p_hat, dtype=float),
        severity_labels,
        np.asarray(ages, dtype=float),
        ticket_titles,
    )


def compute_similarity_matrix(
    ticket_texts: List[str],
    agent_docs: List[str],
    agent_skills_lower: List[List[str]],
) -> np.ndarray:
    # Fit one TF-IDF on combined corpora for a shared space
    combined = agent_docs + ticket_texts
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    vectorizer.fit(combined)
    A = vectorizer.transform(agent_docs)
    T = vectorizer.transform(ticket_texts)

    sim = linear_kernel(T, A)  # shape: (num_tickets, num_agents)

    # Skill verbatim bonus: +0.05 if any agent skill appears in ticket text
    if agent_skills_lower and ticket_texts:
        for j, skill_list in enumerate(agent_skills_lower):
            if not skill_list:
                continue
            skill_list_nonempty = [s for s in skill_list if s]
            if not skill_list_nonempty:
                continue
            for i, ttext in enumerate(ticket_texts):
                # Substring match is sufficient for hackathon baseline
                if any(s in ttext for s in skill_list_nonempty):
                    sim[i, j] += 0.05

    np.clip(sim, 0.0, 1.0, out=sim)
    return sim


def topk_indices_per_row(sim: np.ndarray, k: int) -> np.ndarray:
    num_agents = sim.shape[1]
    if num_agents == 0:
        return np.empty((sim.shape[0], 0), dtype=int)
    k = max(1, min(k, num_agents))
    # Arg sort descending, then take first k
    return np.argsort(-sim, axis=1)[:, :k]


def compute_loads(assigned_counts: np.ndarray, capacities: np.ndarray) -> Tuple[np.ndarray, float]:
    cap_nz = np.maximum(1.0, capacities)
    loads = assigned_counts / cap_nz
    valid = capacities > 0
    r_bar = float(loads[valid].mean()) if np.any(valid) else 0.0
    return loads, r_bar


def greedy_assign(
    agents: List[Dict],
    tickets: List[Dict],
    sim: np.ndarray,
    candidates_idx: np.ndarray,
    p_hat: np.ndarray,
    severity_labels: List[str],
    ages: np.ndarray,
    ticket_ids: List[str],
    ticket_titles: List[str],
    agent_ids: List[str],
    agent_names: List[str],
    agent_skills_lower: List[List[str]],
    agent_skill_name_maps: List[Dict[str, str]],
    agent_skill_level_maps: List[Dict[str, int]],
    capacities: np.ndarray,
    initial_loads: np.ndarray,
    weights: Tuple[float, float, float, float],
    ticket_texts: List[str],
) -> List[Dict]:
    w_s, w_p, w_capacity, w_fair = weights

    num_agents = len(agent_ids)
    num_tickets = len(tickets)

    assigned_counts = initial_loads.copy() if initial_loads.size == num_agents else np.zeros(num_agents, dtype=float)
    results: List[Dict] = []

    # Order tickets by priority descending
    order = np.argsort(-p_hat)

    logger = logging.getLogger(__name__)
    logger.info(
        "Starting assignment: %d tickets, %d agents (topK=%d)",
        num_tickets,
        num_agents,
        candidates_idx.shape[1] if candidates_idx.size else 0,
    )

    for pos, t_idx in enumerate(order.tolist()):
        # Candidate agents by similarity
        if candidates_idx.shape[1] > 0:
            candidates = candidates_idx[t_idx]
        else:
            candidates = np.arange(num_agents, dtype=int)

        loads, r_bar = compute_loads(assigned_counts, capacities)

        # Evaluate candidates under capacity first
        best_agent = -1
        best_score = -1e18
        picked_stretch = False
        best_sim = 0.0

        # First pass: only agents with r_a < 1
        any_under_capacity = False
        for a_idx in candidates:
            r_a = float(loads[a_idx])
            if r_a < 1.0:
                any_under_capacity = True
                S = float(sim[t_idx, a_idx])
                F_a = max(0.0, r_a - r_bar)
                score = w_s * S + w_p * float(p_hat[t_idx]) + w_capacity * (1.0 - r_a) - w_fair * F_a
                if score > best_score:
                    best_score = score
                    best_agent = int(a_idx)
                    best_sim = S

        # If none under capacity among candidates, evaluate all agents (stretch)
        if best_agent == -1:
            for a_idx in range(num_agents):
                r_a = float(loads[a_idx])
                S = float(sim[t_idx, a_idx])
                F_a = max(0.0, r_a - r_bar)
                score = w_s * S + w_p * float(p_hat[t_idx]) + w_capacity * (1.0 - r_a) - w_fair * F_a
                if score > best_score:
                    best_score = score
                    best_agent = int(a_idx)
                    best_sim = S
            picked_stretch = True

        # Prepare rationale and update counts
        chosen_idx = best_agent if best_agent != -1 else int(np.argmax(sim[t_idx]))
        r_a_before = float(loads[chosen_idx])
        assigned_counts[chosen_idx] += 1.0

        agent_id = agent_ids[chosen_idx]
        ticket_id = (
            ticket_ids[t_idx]
            if 0 <= t_idx < len(ticket_ids)
            else str(
                tickets[t_idx].get("ticket_id")
                or tickets[t_idx].get("id")
                or "unknown"
            )
        )

        # Matched skills for rationale (token overlap or synonyms)
        ttext = ticket_texts[t_idx]
        title_text = (ticket_titles[t_idx] if 0 <= t_idx < len(ticket_titles) else "").strip()
        skills_norm = agent_skills_lower[chosen_idx]
        name_map = agent_skill_name_maps[chosen_idx]
        level_map = agent_skill_level_maps[chosen_idx]

        def tokenize(text: str) -> List[str]:
            tokens = re.findall(r"[a-z0-9]+", safe_lower(text))
            return [tok for tok in tokens if len(tok) >= 3]

        ticket_tokens = set(tokenize(ttext + " " + title_text))
        scored_matches: List[Tuple[str, int, int]] = []  # (original_name, level, overlap_count)
        for norm in skills_norm:
            original = name_map.get(norm, norm)
            level = int(level_map.get(norm, 1))
            skill_tokens = set(tokenize(norm))
            # include synonyms as tokens too
            for syn in _synonyms_for_skill(norm):
                skill_tokens.update(tokenize(syn))
            overlap = len(skill_tokens & ticket_tokens)
            if overlap > 0:
                scored_matches.append((original, level, overlap))
        scored_matches.sort(key=lambda x: (x[2], x[1]), reverse=True)
        if scored_matches:
            top_skills_snippet = ", ".join([f"{name} ({lvl})" for name, lvl, _ in scored_matches[:2]])
        else:
            top_skills_snippet = "-"

        rationale_parts = [
            f"skills: {top_skills_snippet}",
            f"severity: {severity_labels[t_idx]}",
            f"age: {ages[t_idx]:.0f}h",
            f"agent_load: {r_a_before:.2f}",
        ]
        if picked_stretch or not any_under_capacity:
            rationale_parts.append("stretch")

        logger.debug(
            "Ticket %s candidates: %s",
            ticket_id,
            [
                {
                    "agent": agent_ids[c],
                    "sim": float(sim[t_idx, c]),
                    "load": float(loads[c]),
                }
                for c in (candidates.tolist() if hasattr(candidates, "tolist") else list(candidates))
            ],
        )
        logger.info(
            "Ticket %s '%s' (sev=%s age=%.1fh p=%.2f) -> %s (%s) (sim=%.3f load=%.2f score=%.3f%s)",
            ticket_id,
            title_text,
            severity_labels[t_idx],
            ages[t_idx],
            float(p_hat[t_idx]),
            agent_id,
            agent_names[chosen_idx] if 0 <= chosen_idx < len(agent_names) else "",
            best_sim,
            r_a_before,
            best_score,
            " STRETCH" if picked_stretch else "",
        )

        results.append(
            {
                "ticket_id": ticket_id,
                "title": title_text,
                "assigned_agent_id": agent_id,
                "rationale": "; ".join(rationale_parts),
            }
        )

    # Final distribution
    loads_final, _ = compute_loads(assigned_counts, capacities)
    dist = [
        {
            "agent": agent_ids[i],
            "assigned": int(assigned_counts[i]),
            "capacity": int(capacities[i]),
            "load": float(loads_final[i]),
        }
        for i in range(num_agents)
    ]
    logger.info("Final distribution (assigned/capacity/load): %s", dist)

    return results


def main() -> None:
    args = parse_args()
    weights = parse_weights(args.weights)

    # Setup logging
    level_name = str(args.log_level).upper().strip()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger(__name__)

    agents, tickets = load_dataset(args.input)
    logger.info("Loaded dataset: %d agents, %d tickets", len(agents), len(tickets))

    (
        agent_ids,
        agent_docs,
        agent_skills_lower,
        capacities,
        agent_names,
        agent_skill_name_maps,
        agent_skill_level_maps,
        initial_loads,
    ) = build_agent_corpus(agents)
    if len(capacities) > 0:
        logger.info(
            "Agent capacities: min=%d mean=%.2f max=%d",
            int(np.min(capacities)),
            float(np.mean(capacities)),
            int(np.max(capacities)),
        )
    logger.debug("Agent sample: %s", agent_ids[:5])
    (
        ticket_ids,
        ticket_texts,
        p_hat,
        severity_labels,
        ages,
        ticket_titles,
    ) = build_ticket_texts_and_priority(
        tickets, alpha=args.alpha
    )
    if p_hat.size > 0:
        logger.info(
            "Priority p_hat: min=%.2f mean=%.2f max=%.2f (alpha=%.2f)",
            float(np.min(p_hat)),
            float(np.mean(p_hat)),
            float(np.max(p_hat)),
            float(args.alpha),
        )

    sim = compute_similarity_matrix(ticket_texts, agent_docs, agent_skills_lower)
    logger.info("Similarity matrix shape: %s", tuple(sim.shape))
    candidates_idx = topk_indices_per_row(sim, args.topk)
    if candidates_idx.size:
        first = 0
        top_agents = [agent_ids[j] for j in candidates_idx[first].tolist()]
        logger.debug("Top-%d agents for first ticket: %s", args.topk, top_agents)

    assignments = greedy_assign(
        agents=agents,
        tickets=tickets,
        sim=sim,
        candidates_idx=candidates_idx,
        p_hat=p_hat,
        severity_labels=severity_labels,
        ages=ages,
        ticket_ids=ticket_ids,
        ticket_titles=ticket_titles,
        agent_ids=agent_ids,
        agent_names=agent_names,
        agent_skills_lower=agent_skills_lower,
        agent_skill_name_maps=agent_skill_name_maps,
        agent_skill_level_maps=agent_skill_level_maps,
        capacities=capacities,
        initial_loads=initial_loads,
        weights=weights,
        ticket_texts=ticket_texts,
    )

    # Ensure output directory exists
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(assignments, f, ensure_ascii=False, indent=2)

    logger.info("Wrote %d assignments to %s", len(assignments), args.output)


if __name__ == "__main__":
    main()


