# Resume Tailoring Helper

A **simplified, experimental** Python tool that uses embeddings and LLMs to rewrite your resume bullets to better match job descriptions, without fabricating experience.

> **Note:** This is a bare-bones proof-of-concept. It demonstrates the core workflow but lacks many features needed for production use (see "What This Script Does NOT Do" below).

## Quick Start

### 1) Create environment
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Prepare inputs
- `my_resume_bullets.txt`: one bullet per line
- `jd.txt` (optional if not using `--jd-url`)

### 3) Optional: set OpenAI key for automatic rewrites
```bash
export OPENAI_API_KEY=sk-...
```
> **Note:** If you skip this step, the tool will print prompts you can paste into ChatGPT manually.

### 4) Run with a local JD file
```bash
python resume_tailor.py --jd-file jd.txt --resume-file my_resume_bullets.txt --topk 8
```

Or run with a job URL:
```bash
python resume_tailor.py --jd-url "https://company.com/jobs/123" --resume-file my_resume_bullets.txt
```

## What You Get

The script outputs a JSON file (default: `tailor_output.json`) containing:
- **Top skills** extracted from the job description using basic semantic similarity
- **Rewritten bullets** tailored to emphasize relevant skills (with simple guardrails)
- **Basic evaluation metrics** (JD overlap score, readability)
- **Diff view** showing before/after changes

You'll also see a summary printed to your console with the rewritten bullets and matched skills.

### What This Script Does

This tool provides the **core workflow** for resume tailoring:
1. Scrapes or reads job descriptions
2. Extracts relevant skills using sentence embeddings
3. Maps your resume bullets to those skills
4. Generates LLM prompts for rewriting (or calls OpenAI directly)
5. Basic term-checking guardrails to catch obvious fabrications

### What This Script Does NOT Do

This is a **proof-of-concept**, not a production system. Here's what's missing:

- **Advanced prompt engineering** – Uses a simple, one-shot prompt without iterative refinement
- **Factual consistency scoring** – No semantic entailment checks or claim verification
- **Multi-model evaluation** – Only uses one embedding model and one LLM
- **Context-aware rewriting** – Doesn't understand your full work history or cross-reference claims
- **ATS optimization** – No keyword density analysis or formatting checks
- **Batch processing** – Processes one resume at a time without job matching pipelines
- **User feedback loops** – No learning from accepted/rejected rewrites
- **Quality rubrics** – Basic token overlap instead of semantic similarity scoring
- **Hallucination detection** – Only catches new technical terms, not subtle exaggerations

These missing pieces are where most of the **hard research** happens.

## Potential Improvements & Research Directions

If you're thinking about extending this script, here are some research directions worth exploring:

### 1. **Better Guardrails & Factual Consistency**
- Semantic entailment models to verify claims
- Multi-stage fact-checking with evidence retrieval
- Confidence scoring for each rewrite
- Cross-referencing bullet claims against your full resume

### 2. **Smarter Prompt Engineering**
- Few-shot prompting with curated examples
- Chain-of-thought reasoning for rewrites
- Temperature/sampling strategies tuned per bullet type
- Iterative refinement loops with self-critique

### 3. **Advanced Evaluation Metrics**
- Semantic similarity (not just token overlap) between bullet and JD
- Perplexity-based hallucination detection
- Human-in-the-loop feedback for continuous improvement
- A/B testing different rewrites with ATS parsers

### 4. **Context-Aware Rewriting**
- Full resume context fed to the model
- Job history analysis to avoid contradictions
- Skill taxonomy mapping (e.g., "React" → "frontend frameworks")
- Industry-specific language adaptation

### 5. **Production Features**
- Batch job processing and ranking
- Real-time ATS simulation
- Version control for resume iterations
- Analytics on rewrite acceptance rates

## About This Work

This simple script demonstrates the **core idea**: AI can help you reframe your real experience without lying. But the devil is in the details.

The missing pieces listed above like prompt tuning, factual consistency checks, evaluation rubrics for honesty are exactly what makes this problem interesting. This small workflow became the seed of something larger I'm exploring called **[Matcha](https://matcharesume.com/)**, a research project studying how AI can reframe real experience in the language of job descriptions without fabrication.

We're experimenting with:
- Prompt tuning across multiple LLMs and temperature settings
- Factual consistency checks using semantic entailment and claim verification
- Evaluation rubrics that score honesty, relevance, and ATS compatibility
- Iterative refinement with human feedback loops

This isn't just about making bullets "sound better"—it's about ensuring AI rewrites are **truthful, verifiable, and effective**.

If you try this framework or have ideas for improving factual rewriting, I'd love to hear your feedback. It's an open-ended exploration, not a product pitch.

**Curious about the research?** Learn more at [matcharesume.com](https://matcharesume.com/).
