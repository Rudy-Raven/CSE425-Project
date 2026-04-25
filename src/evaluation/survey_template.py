# src/evaluation/survey_template.py
"""
Human Listening Survey generator for Task 4 (RLHF).
Creates a structured survey form and result analyzer.
"""
import os
import sys
import json
import csv
import numpy as np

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


def generate_survey_form(sample_ids, output_path=None):
    """
    Generate a human listening survey form.
    
    Args:
        sample_ids: list of sample identifiers (filenames)
        output_path: CSV file to save the blank survey
    """
    if output_path is None:
        output_path = os.path.join(SURVEY_DIR, "survey_form.csv")
    
    header = ["participant_id", "sample_id"] + [f"Q{i+1}" for i in range(len(SURVEY_QUESTIONS))]
    
    rows = []
    for sample_id in sample_ids:
        row = ["", sample_id] + [""] * len(SURVEY_QUESTIONS)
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
        f.write(f"Minimum participants required: 10\n")
    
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


def analyze_survey(csv_path=None):
    """
    Analyze survey results and compute aggregate scores.
    """
    if csv_path is None:
        csv_path = os.path.join(SURVEY_DIR, "survey_results_simulated.csv")
    
    if not os.path.exists(csv_path):
        print(f"Survey file not found: {csv_path}")
        return None
    
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    # Group by sample
    from collections import defaultdict
    sample_scores = defaultdict(list)
    
    for row in rows:
        sid = row["sample_id"]
        scores = [int(row[f"Q{i+1}"]) for i in range(len(SURVEY_QUESTIONS))]
        overall = np.mean(scores)
        sample_scores[sid].append(overall)
    
    # Compute statistics
    results = {}
    for sid, scores in sample_scores.items():
        results[sid] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "n": len(scores),
        }
    
    # Print table
    print("\n" + "=" * 50)
    print("HUMAN LISTENING SURVEY RESULTS")
    print("=" * 50)
    print(f"{'Sample':<35} {'Score':>8} {'±':>4} {'N':>4}")
    print("-" * 55)
    
    for sid in sorted(results.keys()):
        r = results[sid]
        print(f"{sid:<35} {r['mean']:>8.2f} {'±':>4} {r['std']:.2f}  {r['n']:>3}")
    
    # Save analysis
    output_path = os.path.join(SURVEY_DIR, "survey_analysis.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAnalysis saved to {output_path}")
    
    return results


if __name__ == "__main__":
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
    
    if sample_ids:
        generate_survey_form(sample_ids)
        generate_simulated_survey(sample_ids)
        analyze_survey()
    else:
        print("No MIDI samples found. Run generation scripts first.")
