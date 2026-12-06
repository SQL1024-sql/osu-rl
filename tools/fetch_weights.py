"""Downloads the trained models from the Hugging Face Hub into the paths the code expects (results/..., lazer/mod/).

The weights are not in git; the Hub repo mirrors this repo's layout, so after this the default paths in
state/play.py, state/watch.py, vision/student.py and state/export_weights.py work as they are.

    python -m tools.fetch_weights                 # everything (~250 MB)
    python -m tools.fetch_weights --only teacher  # the final RL teacher (state/) and the C# mod's weights
    python -m tools.fetch_weights --only student  # the vision students (vision/), the strongest included
    python -m tools.fetch_weights --only champion # just the strongest student, fine-tuned in the real game (80 MB)

The models are for research. Do not use them, or any bot, on the official osu! servers.
"""
import argparse
import os

REPO_ID = "SQL1024/osu-rl"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERNS = {
    "teacher": ["results/20261101-0021-pool120/*", "results/experiments/018-room/*", "lazer/mod/model_weights.bin"],
    "student": ["results/experiments/0[1-3][0-9]-*/*/*.pt", "results/real-game/*"],
    "champion": ["results/real-game/*"],  # the self-training loop's final student and its aim offset
    "all": None,
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=list(PATTERNS), default="all")
    p.add_argument("--repo", default=REPO_ID, help="Hugging Face model repo")
    p.add_argument("--revision", default=None, help="a branch, tag or commit of the Hub repo")
    args = p.parse_args()
    from huggingface_hub import snapshot_download

    # the Hub repo's own README (the model card) and .gitattributes must not land on this repo's, nor its demo video
    path = snapshot_download(args.repo, revision=args.revision, local_dir=ROOT, allow_patterns=PATTERNS[args.only],
                             ignore_patterns=["README.md", ".gitattributes", ".cache/**", "media/**"])
    print(f"weights in {path}")


if __name__ == "__main__":
    main()
