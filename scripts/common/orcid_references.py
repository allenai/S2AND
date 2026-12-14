"""Bind all stages to the reviewed ORCID exclusion set."""

from __future__ import annotations

from s2and.incremental_linking.contracts import canonical_json_digest

# The September 25 review identifies mixed identities under these ORCIDs.
# Exclude whole groups because the review does not establish each row's owner.
EXCLUDED_ORCID_GROUPS = frozenset(
    {
        "0000-0000-0000-0001",
        "0000-0001-2345-6789",
        "0000-0001-7511-2910",
        "0000-0002-1028-8971",
        "0000-0002-1825-0097",
        "0000-0002-3752-9683",
        "0000-0002-4011-3590",
        "0000-0002-5024-6186",
        "0000-0002-5571-8349",
        "0000-0002-5982-8983",
        "0000-0003-1855-6181",
        "0000-0003-3393-8460",
        "0000-0003-3895-7409",
        "0009-0004-4499-3929",
        # The November 20 review identifies five more mixed-identity groups.
        "0000-0001-5373-2326",
        "0000-0001-8915-3377",
        "0000-0002-0786-7307",
        "0009-0005-6326-4470",
        "0009-0009-5657-3485",
    }
)


def excluded_orcid_groups_digest() -> str:
    """Return the digest of the current ORCID exclusions."""
    return canonical_json_digest(sorted(EXCLUDED_ORCID_GROUPS))
