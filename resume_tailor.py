#!/usr/bin/env python3
"""
Resume Tailoring Helper — Python + LLMs

Workflow:
1) Collect & clean a job description (URL or text)
2) Extract core skills (embeddings over a skill bank)
3) Map resume bullets to those skills
4) Rewrite bullets with an LLM (truth-preserving)
5) Guardrails + simple evaluation

Usage examples:
  python resume_tailor.py --jd-url "https://company.com/jobs/123" --resume-file my_resume_bullets.txt
  python resume_tailor.py --jd-file jd.txt --resume-file my_resume_bullets.txt --topk 8

Notes:
- OpenAI is optional. If OPENAI_API_KEY is present, it will try an LLM rewrite.
- If not, it prints the exact prompt so you can paste it into ChatGPT manually.
"""

import os
import re
import json
import argparse
import difflib
from typing import List, Tuple, Set, Dict

# --- Optional imports guarded at runtime ---
try:
    import requests
    from bs4 import BeautifulSoup
except Exception:
    requests = None
    BeautifulSoup = None

try:
    from sentence_transformers import SentenceTransformer, util
except Exception:
    SentenceTransformer = None
    util = None

try:
    import textstat
except Exception:
    textstat = None

# OpenAI is OPTIONAL
OPENAI_AVAILABLE = False
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False


# ---------------------------
# 1) JD COLLECTION & CLEANING
# ---------------------------

def fetch_jd_from_url(url: str) -> str:
    if requests is None or BeautifulSoup is None:
        raise RuntimeError("Install requests and beautifulsoup4 to fetch a JD from URL.")
    html = requests.get(url, timeout=30).text
    text = BeautifulSoup(html, "html.parser").get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

SECTION_PATTERNS = [
    r"(responsibilit(y|ies)|what you'll do|what you will do|your impact).*?(?=(requirement|qualif|nice to have|about|benefit|location|compensation|$))",
    r"(requirement|qualif(ication)?s).*?(?=(responsibilit|about|benefit|location|compensation|$))",
]

def focus_relevant_sections(jd_text: str) -> str:
    """Try to slice to Responsibilities/Requirements; fallback to full text."""
    lower = jd_text.lower()
    snippets = []
    for pat in SECTION_PATTERNS:
        m = re.search(pat, lower, flags=re.DOTALL)
        if m:
            start, end = m.span()
            snippets.append(jd_text[start:end])
    if snippets:
        core = " ".join(snippets)
    else:
        core = jd_text
    # normalize whitespace
    core = re.sub(r"\s+", " ", core).strip()
    return core


# ---------------------------------
# 2) SKILL EXTRACTION (EMBEDDINGS)
# ---------------------------------

DEFAULT_SKILL_BANK = [
    # Add/trim as you like:
    "python", "java", "javascript", "typescript", "react", "next.js", "node.js",
    "sql", "postgres", "mysql", "mongodb", "redis",
    "aws", "gcp", "azure",
    "docker", "kubernetes", "terraform", "ci/cd", "github actions",
    "linux", "bash",
    "microservices", "rest", "grpc", "graphql",
    "data pipelines", "etl", "spark", "airflow",
    "monitoring", "logging", "prometheus", "grafana",
    "testing", "unit tests", "integration tests",
    "security", "oauth", "jwt",
    "nlp", "embeddings", "rag", "transformers",
]

def load_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    if SentenceTransformer is None or util is None:
        raise RuntimeError("Install sentence-transformers to use embeddings.")
    return SentenceTransformer(model_name)

def extract_top_skills(jd_core_text: str, skill_bank: List[str], topk: int = 10,
                       embedder=None) -> List[str]:
    """Rank skills by semantic similarity to the JD text."""
    if embedder is None:
        embedder = load_embedder()
    jd_vec = embedder.encode(jd_core_text, convert_to_tensor=True)
    bank_vecs = embedder.encode(skill_bank, convert_to_tensor=True)
    sims = util.cos_sim(jd_vec, bank_vecs).cpu().tolist()[0]  # list of floats
    ranking = sorted(zip(skill_bank, sims), key=lambda x: x[1], reverse=True)
    top = [s for s, _ in ranking[:topk]]
    return top


# -----------------------------------------
# 3) MAP RESUME BULLETS → EXTRACTED SKILLS
# -----------------------------------------

def map_bullets_to_skills(bullets: List[str], skills: List[str], embedder=None,
                          topn: int = 2) -> Dict[str, List[str]]:
    if embedder is None:
        embedder = load_embedder()
    skill_vecs = embedder.encode(skills, convert_to_tensor=True)
    mapping = {}
    for b in bullets:
        b_vec = embedder.encode(b, convert_to_tensor=True)
        sims = util.cos_sim(b_vec, skill_vecs).cpu().tolist()[0]
        top_idxs = sorted(range(len(skills)), key=lambda i: sims[i], reverse=True)[:topn]
        mapping[b] = [skills[i] for i in top_idxs]
    return mapping


# ----------------------------
# 4) TRUTH-PRESERVING REWRITE
# ----------------------------

BASE_PROMPT = """You are a careful, truth-preserving writing assistant.
Rewrite the resume bullet to better align with the job requirements, without adding facts or technologies not present in the original bullet or the job description skills.

Job Description Skills (evidence): {jd_skills}
Original Resume Bullet: "{bullet}"

Rules:
- Keep all facts true.
- Emphasize relevant skills naturally and succinctly.
- Do NOT introduce new tools, roles, or metrics that are not implied in the bullet or the JD skills.
- Keep it one sentence; professional tone.
Return ONLY the rewritten bullet.
"""

def build_prompt(bullet: str, jd_skills: List[str]) -> str:
    return BASE_PROMPT.format(jd_skills=jd_skills, bullet=bullet)

def call_openai(prompt: str, model: str = "gpt-4o-mini") -> str:
    """Uses OpenAI if available & API key set; else raises."""
    if not OPENAI_AVAILABLE:
        raise RuntimeError("OpenAI client not installed. `pip install openai`.")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set.")
    client = OpenAI()
    # Using the Chat Completions API
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=120,
        temperature=0.2,
    )
    out = resp.choices[0].message.content.strip()
    return out

TECH_TOKEN_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9\.\+\#\-]{1,30}")

def extract_terms(text: str) -> Set[str]:
    """Very light-weight tokenization for guardrails."""
    toks = [t.lower() for t in TECH_TOKEN_PATTERN.findall(text)]
    return set(toks)

def guardrail_check(original: str, rewritten: str, allowed_terms: Set[str]) -> Tuple[bool, Set[str]]:
    """
    Ensure rewritten bullet doesn't introduce suspicious new terms.
    Return (ok, new_terms_detected)
    """
    rw_terms = extract_terms(rewritten)
    new_terms = {t for t in rw_terms if t not in allowed_terms}
    ok = len(new_terms) == 0
    return ok, new_terms

def truth_preserving_rewrite(bullet: str, jd_skills: List[str],
                             jd_text: str) -> Tuple[str, Dict]:
    """
    Build prompt + (optionally) call OpenAI. If no API, return prompt for manual use.
    Returns (rewritten_text_or_prompt, meta)
    """
    prompt = build_prompt(bullet, jd_skills)
    meta = {"prompt": prompt, "used_openai": False}

    # Allowed terms for guardrail: original bullet terms + JD terms + JD skills
    allowed = extract_terms(bullet) | extract_terms(jd_text) | set([s.lower() for s in jd_skills])

    # Try OpenAI if available
    if OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
        try:
            rewritten = call_openai(prompt)
            ok, new_terms = guardrail_check(bullet, rewritten, allowed)
            meta.update({"guardrail_ok": ok, "guardrail_new_terms": list(new_terms)})
            if not ok:
                # If the model introduced suspicious terms, append a soft warning.
                rewritten += "  [Review: new terms detected → " + ", ".join(sorted(new_terms)) + "]"
            meta["used_openai"] = True
            return rewritten, meta
        except Exception as e:
            meta["error"] = f"OpenAI call failed: {e}"

    # Fallback: return the prompt so user can paste it into ChatGPT manually
    return f"[PASTE THIS PROMPT INTO CHATGPT]\n\n{prompt}", meta


# ----------------
# 5) EVALUATION(S)
# ----------------

def jd_overlap_score(text: str, jd_text: str) -> int:
    """Rough overlap count (set intersection of lowercased tokens)."""
    t1 = set(text.lower().split())
    t2 = set(jd_text.lower().split())
    return len(t1 & t2)

def readability(text: str) -> float:
    if textstat is None:
        return 0.0
    # Positive is “easier to read” on Flesch; just report the number
    return float(textstat.flesch_reading_ease(text))


# ---------------
# I/O UTILITIES
# ---------------

def read_lines(path: str) -> List[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
            if not lines:
                raise ValueError(f"File '{path}' is empty or contains no valid lines.")
            return lines
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {path}")
    except Exception as e:
        raise RuntimeError(f"Error reading file '{path}': {e}")

def dump_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ---------------
# MAIN PIPELINE
# ---------------

def run_pipeline(
    jd_text: str,
    resume_bullets: List[str],
    skill_bank: List[str],
    topk_skills: int = 8,
    topn_map: int = 2,
) -> Dict:
    core = focus_relevant_sections(jd_text)
    embedder = load_embedder()

    top_skills = extract_top_skills(core, skill_bank, topk=topk_skills, embedder=embedder)
    mapping = map_bullets_to_skills(resume_bullets, top_skills, embedder=embedder, topn=topn_map)

    results = []
    for bullet in resume_bullets:
        jd_skills_for_bullet = mapping[bullet]
        rewritten, meta = truth_preserving_rewrite(bullet, jd_skills_for_bullet, core)

        # Simple evaluation (only meaningful if a real rewrite happened)
        before_overlap = jd_overlap_score(bullet, core)
        after_overlap = jd_overlap_score(rewritten, core)
        before_read = readability(bullet)
        after_read = readability(rewritten)

        # diff for visibility
        diff_lines = list(difflib.unified_diff([bullet], [rewritten], lineterm=""))
        results.append({
            "original": bullet,
            "jd_skills_for_bullet": jd_skills_for_bullet,
            "rewritten_or_prompt": rewritten,
            "eval": {
                "jd_overlap_before": before_overlap,
                "jd_overlap_after": after_overlap,
                "readability_before": before_read,
                "readability_after": after_read,
            },
            "diff": diff_lines,
            "meta": meta,
        })

    return {
        "jd_top_skills": top_skills,
        "mapping": mapping,
        "results": results,
    }


def main():
    ap = argparse.ArgumentParser(description="Tailor resume bullets with Python + LLMs (truth-preserving).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--jd-url", type=str, help="URL to job description")
    src.add_argument("--jd-file", type=str, help="Path to a text file containing the JD")
    ap.add_argument("--resume-file", type=str, required=True, help="Text file with one bullet per line")
    ap.add_argument("--skill-bank", type=str, help="Optional path to JSON list of known skills")
    ap.add_argument("--topk", type=int, default=8, help="Top K skills to extract from JD")
    ap.add_argument("--topn-map", type=int, default=2, help="Top N skills to map per bullet")
    ap.add_argument("--out", type=str, default="tailor_output.json", help="Where to save JSON results")
    args = ap.parse_args()

    # 1) Load JD text
    if args.jd_url:
        try:
            jd_text = fetch_jd_from_url(args.jd_url)
        except Exception as e:
            print(f"Error fetching JD from URL: {e}")
            return
    else:
        try:
            with open(args.jd_file, "r", encoding="utf-8") as f:
                jd_text = f.read()
            if not jd_text.strip():
                print(f"Error: JD file '{args.jd_file}' is empty.")
                return
        except FileNotFoundError:
            print(f"Error: JD file not found: {args.jd_file}")
            return
        except Exception as e:
            print(f"Error reading JD file: {e}")
            return

    # 2) Load resume bullets
    try:
        resume_bullets = read_lines(args.resume_file)
    except Exception as e:
        print(f"Error loading resume bullets: {e}")
        return

    # 3) Skill bank
    if args.skill_bank:
        try:
            with open(args.skill_bank, "r", encoding="utf-8") as f:
                skill_bank = json.load(f)
            if not isinstance(skill_bank, list):
                print("Error: Skill bank must be a JSON list.")
                return
        except FileNotFoundError:
            print(f"Error: Skill bank file not found: {args.skill_bank}")
            return
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON in skill bank file: {e}")
            return
        except Exception as e:
            print(f"Error loading skill bank: {e}")
            return
    else:
        skill_bank = DEFAULT_SKILL_BANK

    # 4) Run
    output = run_pipeline(
        jd_text=jd_text,
        resume_bullets=resume_bullets,
        skill_bank=skill_bank,
        topk_skills=args.topk,
        topn_map=args.topn_map,
    )

    dump_json(output, args.out)
    print(f"\nDone. Results saved to: {args.out}\n")

    # Pretty print a quick summary to console:
    print("Top JD Skills:", output["jd_top_skills"])
    for item in output["results"]:
        print("\n---")
        print("Original:", item["original"])
        print("JD skills for bullet:", item["jd_skills_for_bullet"])
        print("Rewritten or Prompt:")
        print(item["rewritten_or_prompt"])
        print("Eval:", item["eval"])
        if item["meta"].get("guardrail_new_terms"):
            print("Guardrail new terms:", item["meta"]["guardrail_new_terms"])


if __name__ == "__main__":
    main()
