import json
import random
from typing import List, Dict, Any, Tuple

import nltk
from nltk.corpus import wordnet
from nltk import pos_tag, word_tokenize


def nltk_pos_to_wordnet(tag: str):
    """Map NLTK POS tags to WordNet POS tags."""
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return None


def get_synonyms(word: str, wn_pos):
    """Get synonyms of a word from WordNet, excluding the word itself."""
    synonyms = set()
    for syn in wordnet.synsets(word, pos=wn_pos):
        for lemma in syn.lemmas():
            name = lemma.name().replace("_", " ")
            lw = word.lower()
            ln = name.lower()
            # Filter out exact matches and substring relations (e.g., run / runs).
            if lw == ln:
                continue
            if lw in ln or ln in lw:
                continue
            synonyms.add(name)
    return list(synonyms)


def synonym_perturb_sentence(
    text: str,
    strength: float,
    seed: int | None = None,
    num_candidates: int = 1,
    allowed_pos: List[str] | None = None,
    min_synonyms: int = 1,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Apply synonym substitution to a sentence.

    Args:
        text: Input sentence.
        strength: Float in [0, 1], fraction of candidate tokens to replace.
        seed: Optional random seed for reproducibility.
        num_candidates: For each replaced token, how many candidate
                new words to keep in "perturb".
        allowed_pos: Optional list of POS tags (Penn Treebank style,
            e.g. ["NN", "NNS", "JJ"]) that are eligible for
            replacement. If None or empty, all POS are allowed.
        min_synonyms: Only tokens with at least this many synonyms
            (in WordNet) are considered replaceable.

    Returns:
        new_text: The perturbed sentence.
        perturb_info: A list of dicts, each describing one replacement with
                  keys: "index", "orig", "new" (list of strings).
    """
    if seed is not None:
        random.seed(seed)

    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)

    candidate_indices: List[int] = []
    candidates_synonyms: List[list[str]] = []
    candidates_pos: List[str] = []

    # Normalize allowed_pos: None or [] -> no restriction
    allowed_pos_set = set(allowed_pos) if allowed_pos else None

    for i, (tok, pos) in enumerate(tagged):
        # If user restricts which POS can be replaced, enforce here
        if allowed_pos_set is not None and pos not in allowed_pos_set:
            continue

        wn_pos = nltk_pos_to_wordnet(pos)
        if wn_pos is None:
            continue
        syns = get_synonyms(tok, wn_pos)
        # Require at least min_synonyms candidates
        if not syns or len(syns) < max(1, min_synonyms):
            continue
        candidate_indices.append(i)
        candidates_synonyms.append(syns)
        candidates_pos.append(pos)

    if not candidate_indices or strength <= 0:
        return text, []

    num_to_replace = int(len(candidate_indices) * strength)
    if num_to_replace <= 0:
        num_to_replace = 1
    num_to_replace = min(num_to_replace, len(candidate_indices))

    selected_positions = set(random.sample(range(len(candidate_indices)), num_to_replace))

    new_tokens = tokens[:]
    perturb_info: List[Dict[str, Any]] = []
    for local_idx, token_idx in enumerate(candidate_indices):
        if local_idx not in selected_positions:
            continue
        syn_list = candidates_synonyms[local_idx]
        if not syn_list:
            continue
        # Shuffle synonyms and keep the first `num_candidates` as candidates.
        random.shuffle(syn_list)
        selected_news = syn_list[: max(1, num_candidates)]
        # Use the first candidate as the actual replacement.
        new_word = selected_news[0]
        if tokens[token_idx][0].isupper():
            new_word = new_word[0].upper() + new_word[1:]
        if new_word != tokens[token_idx]:
            perturb_info.append(
                {
                    "index": token_idx,
                    "orig": tokens[token_idx],
                    "pos": candidates_pos[local_idx],
                    "new": selected_news,
                }
            )
        new_tokens[token_idx] = new_word

    return " ".join(new_tokens), perturb_info


def process_jsonl(
    input_path: str,
    output_path: str,
    strength: float,
    seed: int = 42,
    num_candidates: int = 1,
    allowed_pos: List[str] | None = None,
    min_synonyms: int = 1,
) -> None:
    """Process a JSONL file, perturbing the `text` field of each line.

    Output format per line:
        {
            "text": <original text>,
            "label": <original label if exists>,
            "perturb": [
                {"index": i, "orig": "original_word", "new": ["new_word1", ...]},
                ...
            ]
        }

    Args:
        input_path: Path to input JSONL file.
        output_path: Path to output JSONL file.
        strength: Float in [0, 1], perturbation strength.
        seed: Global random seed.
        num_candidates: Number of candidate new words stored per orig word.
        allowed_pos: Optional list of POS tags (Penn Treebank style)
            that are eligible for replacement.
        min_synonyms: Minimum number of synonyms required for a token
            to be considered for replacement.
    """
    if not (0.0 <= strength <= 1.0):
        raise ValueError("strength must be in [0, 1]")

    random.seed(seed)

    with open(input_path, "r", encoding="utf-8") as fin, open(
        output_path, "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("text", "")
            label = obj.get("label", None)

            perturbed_text, perturb_info = synonym_perturb_sentence(
                text,
                strength,
                num_candidates=num_candidates,
                allowed_pos=allowed_pos,
                min_synonyms=min_synonyms,
            )

            out_obj: Dict[str, Any] = {
                "text": text,
                "perturb": perturb_info,
            }
            if label is not None:
                out_obj["label"] = label

            fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Synonym-based perturbation for JSONL datasets (NLTK WordNet)."
    )
    parser.add_argument("--input", type=str, required=True, help="Input JSONL path")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL path")
    parser.add_argument(
        "--strength",
        type=float,
        default=0.2,
        help="Perturbation strength in [0, 1], fraction of candidate tokens to replace.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--num_candidates",
        type=int,
        default=1,
        help="Number of candidate new words to store per perturbed token.",
    )
    parser.add_argument(
        "--allowed_pos",
        type=str,
        default="",
        help=(
            "Comma-separated list of POS tags (Penn Treebank) that are "
            "eligible for replacement, e.g. 'NN,NNS,JJ'. Empty means no "
            "restriction (all POS)."
        ),
    )
    parser.add_argument(
        "--min_synonyms",
        type=int,
        default=1,
        help=(
            "Minimum number of synonyms (in WordNet) required for a token "
            "to be considered for replacement."
        ),
    )

    args = parser.parse_args()

    # Parse allowed_pos from comma-separated string to list, ignore empty items
    allowed_pos_list = [
        tag.strip()
        for tag in args.allowed_pos.split(",")
        if tag.strip()
    ] or None

    process_jsonl(
        input_path=args.input,
        output_path=args.output,
        strength=args.strength,
        seed=args.seed,
        num_candidates=max(1, args.num_candidates),
        allowed_pos=allowed_pos_list,
        min_synonyms=max(1, args.min_synonyms),
    )
