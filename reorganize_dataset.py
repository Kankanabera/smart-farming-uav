"""
Archived: in-place dataset reorganization is intentionally disabled.

The previous implementation moved class folders inside the source dataset and could
irreversibly alter experiment inputs. Use manifest-driven scripts instead:
- source_split.py
- create_binary_dataset.py

Legacy script is preserved at archive/reorganize_dataset.py.
"""


def reorganize_dataset(_dataset_dir):
    raise RuntimeError(
        "reorganize_dataset.py is archived and disabled to prevent destructive in-place moves. "
        "Use source_split.py/create_binary_dataset.py instead."
    )


if __name__ == "__main__":
    reorganize_dataset("")
