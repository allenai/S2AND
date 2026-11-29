import numpy as np

from s2and import feature_port
from s2and.data import ANDData
from s2and.featurizer import FeaturizationInfo
from tests.helpers import build_arrow_training_dataset, tiny_name_counts_index


def _short_coauthor_dataset(name: str) -> ANDData:
    signatures = {
        signature_id: {
            "author_info": {
                "first": "Alice",
                "middle": "",
                "last": "Smith",
                "suffix": None,
                "position": 0,
                "email": None,
                "affiliations": [],
                "block": "a smith",
            },
            "signature_id": signature_id,
            "paper_id": paper_id,
        }
        for signature_id, paper_id in (("s1", 1), ("s2", 2))
    }
    papers = {
        str(paper_id): {
            "paper_id": paper_id,
            "title": title,
            "abstract": "",
            "journal_name": "",
            "venue": "",
            "year": year,
            "authors": [
                {"position": 0, "author_name": "Alice Smith"},
                {"position": 1, "author_name": "Li"},
            ],
            "references": [],
        }
        for paper_id, title, year in (
            (1, "Short coauthor parity study", 2024),
            (2, "Short coauthor parity followup", 2025),
        )
    }
    return ANDData(
        signatures,
        papers,
        clusters={},
        name=name,
        mode="inference",
        name_counts_index=tiny_name_counts_index(),
        preprocess=True,
        n_jobs=1,
    )


def test_short_coauthor_tokens_count_as_shared_coauthors(tmp_path):
    """A two-letter coauthor name ("Li") still yields character grams, so equal coauthors score 1.0."""
    dataset = build_arrow_training_dataset(_short_coauthor_dataset("short_coauthor_rust"), tmp_path)
    rust_featurizer = feature_port._get_rust_featurizer(dataset)  # noqa: SLF001
    index = {str(signature_id): position for position, signature_id in enumerate(rust_featurizer.signature_ids())}
    rust_features = np.asarray(
        rust_featurizer.featurize_pairs_matrix_indexed([(index["s1"], index["s2"])], None, 1, np.nan),
        dtype=np.float64,
    )[0]
    coauthor_similarity_idx = FeaturizationInfo().feature_group_to_index["coauthor_similarity"][1]

    assert rust_features[coauthor_similarity_idx] == 1.0
