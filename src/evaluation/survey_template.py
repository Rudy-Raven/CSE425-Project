# src/evaluation/survey_template.py
"""
Human listening survey utilities for Task 4 (RLHF).

Supports both:
1) Standard multi-participant human study.
2) Single-rater self-assessment with repeated sessions and randomized sample order.
"""
import os
import sys
import json
import csv
import numpy as np
import argparse
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.config import OUTPUT_DIR

SURVEY_DIR = os.path.join(OUTPUT_DIR, "survey_results")
os.makedirs(SURVEY_DIR, exist_ok=True)


SURVEY_QUESTIONS = [
    "Overall musical quality (1=terrible, 5=excellent)",
    "Melodic coherence — does it sound like a real melody? (1=random, 5=very coherent)",
    "Rhythmic quality — is the rhythm consistent? (1=erratic, 5=very consistent)",
    "Creativity — does it feel novel? (1=boring/repetitive, 5=very creative)",
    "Would you listen to this again? (1=never, 5=definitely)",
]


def _model_from_sample_id(sample_id):
    """Infer model label from sample filename."""
    sid = sample_id.lower()
    if "random" in sid:
        return "Random"
    if "markov" in sid:
        return "Markov"
    if "ae_" in sid or "autoencoder" in sid:
        return "Task1_AE"
    if "vae_" in sid:
        return "Task2_VAE"
    if "transformer" in sid:
        return "Task3_Transformer"
    if "before" in sid:
        return "Task4_Before_RLHF"
    if "after" in sid or "rlhf" in sid:
        return "Task4_After_RLHF"
    return "Unknown"


def generate_survey_form(sample_ids, output_path=None, include_model_hint=True):
    """
    Generate a human listening survey form.
    
    Args:
        sample_ids: list of sample identifiers (filenames)
        output_path: CSV file to save the blank survey
    """
    if output_path is None:
        output_path = os.path.join(SURVEY_DIR, "survey_form.csv")
    
    header = ["participant_id", "sample_id"]
    if include_model_hint:
        header.append("model_hint")
    header += [f"Q{i+1}" for i in range(len(SURVEY_QUESTIONS))]
    
    rows = []
    for sample_id in sample_ids:
        row = ["", sample_id]
        if include_model_hint:
            row.append(_model_from_sample_id(sample_id))
        row += [""] * len(SURVEY_QUESTIONS)
        rows.append(row)
    
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    
    # Also generate a readable version
    readme_path = os.path.join(SURVEY_DIR, "SURVEY_INSTRUCTIONS.txt")
    with open(readme_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("HUMAN LISTENING SURVEY — Music Generation Quality\n")
        f.write("=" * 60 + "\n\n")
        f.write("Instructions:\n")
        f.write("1. Listen to each MIDI sample using any MIDI player\n")
        f.write("2. Rate each sample on a scale of 1-5 for each question\n")
        f.write("3. Fill in the survey_form.csv with your ratings\n")
        f.write("4. Save and return the completed CSV\n\n")
        f.write("Questions:\n")
        for i, q in enumerate(SURVEY_QUESTIONS):
            f.write(f"  Q{i+1}: {q}\n")
        f.write(f"\nSamples to evaluate: {len(sample_ids)}\n")
        f.write(f"Recommended participants: >=10 (or self-assessment sessions >=3)\n")
    
    print(f"Survey form saved to {output_path}")
    print(f"Instructions saved to {readme_path}")
    return output_path


def generate_simulated_survey(sample_ids, num_participants=10, seed=42):
    """
    Generate simulated survey data for demonstration.
    Uses proxy reward scores as baseline and adds noise.
    """
    rng = np.random.default_rng(seed)
    
    results = []
    for pid in range(1, num_participants + 1):
        for sid in sample_ids:
            # Base score varies by model type
            if "random" in sid.lower():
                base = 1.5
            elif "markov" in sid.lower():
                base = 2.5
            elif "ae_" in sid.lower() or "autoencoder" in sid.lower():
                base = 3.0
            elif "vae_" in sid.lower():
                base = 3.5
            elif "transformer" in sid.lower():
                base = 4.0
            elif "after" in sid.lower() or "rlhf" in sid.lower():
                base = 4.5
            elif "before" in sid.lower():
                base = 3.2
            else:
                base = 3.0
            
            scores = []
            for _ in range(len(SURVEY_QUESTIONS)):
                score = base + rng.normal(0, 0.5)
                score = max(1, min(5, round(score)))
                scores.append(int(score))
            
            results.append({
                "participant_id": f"P{pid:02d}",
                "sample_id": sid,
                **{f"Q{i+1}": s for i, s in enumerate(scores)},
            })
    
    # Save as CSV
    output_path = os.path.join(SURVEY_DIR, "survey_results_simulated.csv")
    fieldnames = ["participant_id", "sample_id"] + [f"Q{i+1}" for i in range(len(SURVEY_QUESTIONS))]
    
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"Simulated survey results saved to {output_path}")
    return results


def generate_self_assessment_forms(sample_ids, num_sessions=3, seed=123):
    """
    Generate multiple randomized self-assessment CSV forms.

    Why this helps:
    - Repeated sessions reduce one-off bias.
    - Randomized order limits recency/anchoring effects.
    - Blind IDs hide model identity during scoring.
    """
    rng = np.random.default_rng(seed)
    forms = []
    key_rows = []

    for session in range(1, num_sessions + 1):
        shuffled = sample_ids.copy()
        rng.shuffle(shuffled)
        out_csv = os.path.join(SURVEY_DIR, f"self_assessment_session_{session}.csv")

        header = ["participant_id", "session_id", "blind_id", "sample_id"] + [f"Q{i+1}" for i in range(len(SURVEY_QUESTIONS))]
        rows = []

        for i, sample_id in enumerate(shuffled, start=1):
            blind_id = f"S{session:02d}_C{i:03d}"
            rows.append(["self", f"session_{session}", blind_id, sample_id] + [""] * len(SURVEY_QUESTIONS))
            key_rows.append({
                "session_id": f"session_{session}",
                "blind_id": blind_id,
                "sample_id": sample_id,
                "model": _model_from_sample_id(sample_id),
            })

        with open(out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

        forms.append(out_csv)

    key_path = os.path.join(SURVEY_DIR, "self_assessment_blind_key.csv")
    with open(key_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["session_id", "blind_id", "sample_id", "model"])
        writer.writeheader()
        writer.writerows(key_rows)

    protocol_path = os.path.join(SURVEY_DIR, "SELF_ASSESSMENT_PROTOCOL.txt")
    with open(protocol_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("TASK 4 SELF-ASSESSMENT PROTOCOL (Single Evaluator)\n")
        f.write("=" * 70 + "\n\n")
        f.write("Use this when external participants are unavailable.\n\n")
        f.write("Recommended protocol:\n")
        f.write("1. Complete at least 3 sessions on different times/days.\n")
        f.write("2. Use one randomized CSV per session.\n")
        f.write("3. Listen in same environment (same device/volume/headphones).\n")
        f.write("4. Score all questions from 1 to 5.\n")
        f.write("5. Do not open blind key until all sessions are finished.\n\n")
        f.write("Limitation statement for report:\n")
        f.write("- Human scores are self-assessed (single evaluator), so results may contain subjective bias.\n")
        f.write("- Repeated randomized sessions are used to partially reduce ordering and consistency bias.\n")

    print(f"Generated {len(forms)} self-assessment session forms in {SURVEY_DIR}")
    print(f"Blind key saved to {key_path}")
    print(f"Protocol saved to {protocol_path}")
    return forms


def _rows_from_csv(csv_path):
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        return list(reader)


def analyze_survey(csv_path=None):
    """
    Analyze survey results and compute aggregate scores.
    """
    if csv_path is None:
        csv_path = os.path.join(SURVEY_DIR, "survey_results_simulated.csv")
    
    if not os.path.exists(csv_path):
        print(f"Survey file not found: {csv_path}")
        return None
    
    rows = _rows_from_csv(csv_path)
    
    # Group by sample
    from collections import defaultdict
    sample_scores = defaultdict(list)
    
    skipped_incomplete = 0
    for row in rows:
        sid = row["sample_id"]
        raw_scores = [row.get(f"Q{i+1}", "").strip() for i in range(len(SURVEY_QUESTIONS))]
        if any(v == "" for v in raw_scores):
            skipped_incomplete += 1
            continue
        scores = [int(v) for v in raw_scores]
        overall = np.mean(scores)
        sample_scores[sid].append(overall)
    
    if skipped_incomplete > 0:
        print(f"Skipped {skipped_incomplete} incomplete row(s) with missing ratings.")

    if len(sample_scores) == 0:
        print("No fully rated rows found. Please fill Q1-Q5 for at least one sample.")
        return None

    # Compute statistics
    results = {}
    for sid, scores in sample_scores.items():
        results[sid] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "n": len(scores),
        }
    
    # Print per-sample table
    print("\n" + "=" * 50)
    print("HUMAN LISTENING SURVEY RESULTS")
    print("=" * 50)
    print(f"{'Sample':<35} {'Score':>8} {'±':>4} {'N':>4}")
    print("-" * 55)
    
    for sid in sorted(results.keys()):
        r = results[sid]
        print(f"{sid:<35} {r['mean']:>8.2f} {'±':>4} {r['std']:.2f}  {r['n']:>3}")
    
    # Aggregate by model
    model_bucket = {}
    for sid, r in results.items():
        model = _model_from_sample_id(sid)
        model_bucket.setdefault(model, []).append(r["mean"])

    model_summary = {}
    for model, vals in model_bucket.items():
        model_summary[model] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "n_samples": len(vals),
        }

    print("\n" + "=" * 50)
    print("MODEL-WISE HUMAN SCORES")
    print("=" * 50)
    print(f"{'Model':<24} {'Score':>8} {'±':>4} {'N':>4}")
    print("-" * 45)
    for model in sorted(model_summary.keys()):
        r = model_summary[model]
        print(f"{model:<24} {r['mean']:>8.2f} {'±':>4} {r['std']:.2f}  {r['n_samples']:>3}")

    # Save analysis
    output_path = os.path.join(SURVEY_DIR, "survey_analysis.json")
    with open(output_path, "w") as f:
        json.dump(
            {
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "by_sample": results,
                "by_model": model_summary,
            },
            f,
            indent=2
        )
    print(f"\nAnalysis saved to {output_path}")
    
    return {"by_sample": results, "by_model": model_summary}


def analyze_self_assessment(glob_prefix="self_assessment_session_"):
    """
    Aggregate all self-assessment session CSV files.
    """
    files = sorted(
        [
            os.path.join(SURVEY_DIR, f)
            for f in os.listdir(SURVEY_DIR)
            if f.startswith(glob_prefix) and f.endswith(".csv")
        ]
    )
    if not files:
        print("No self-assessment session CSV files found.")
        return None

    rows = []
    for fp in files:
        rows.extend(_rows_from_csv(fp))

    merged_path = os.path.join(SURVEY_DIR, "self_assessment_merged.csv")
    fieldnames = ["participant_id", "session_id", "blind_id", "sample_id"] + [f"Q{i+1}" for i in range(len(SURVEY_QUESTIONS))]
    with open(merged_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Merged {len(files)} session files into {merged_path}")
    return analyze_survey(merged_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Survey utility for music generation evaluation.")
    parser.add_argument("--mode", choices=["standard", "self", "simulated"], default="self")
    parser.add_argument("--sessions", type=int, default=3, help="Number of self-assessment sessions")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    # Collect sample IDs from all model outputs
    sample_ids = []
    dirs_to_check = [
        ("baselines/random", "random"),
        ("baselines/markov", "markov"),
        ("task1/samples", "ae"),
        ("task2/samples", "vae"),
        ("task3/samples", "transformer"),
        ("task4/before_rlhf", "before"),
        ("task4/after_rlhf", "after"),
    ]
    
    for subdir, prefix in dirs_to_check:
        full_dir = os.path.join(OUTPUT_DIR, subdir)
        if os.path.exists(full_dir):
            for f in sorted(os.listdir(full_dir)):
                if f.endswith((".mid", ".midi")):
                    sample_ids.append(f)
    
    if sample_ids and not args.analyze_only:
        if args.mode == "standard":
            generate_survey_form(sample_ids, include_model_hint=True)
            print("Fill in survey_form.csv and then run with --analyze-only for analysis.")
        elif args.mode == "simulated":
            generate_survey_form(sample_ids, include_model_hint=True)
            generate_simulated_survey(sample_ids)
            analyze_survey()
        else:
            # default: self-assessment path
            generate_self_assessment_forms(sample_ids, num_sessions=args.sessions, seed=args.seed)
            print("After completing all self-assessment session CSV files, run:")
            print("  python -m src.evaluation.survey_template --mode self --analyze-only")
    elif args.analyze_only:
        if args.mode == "self":
            analyze_self_assessment()
        else:
            analyze_survey()
    else:
        print("No MIDI samples found. Run generation scripts first.")
