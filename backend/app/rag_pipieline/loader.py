from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class CourseDocument:
    """Raw course material loaded from disk, storage, or an LMS."""

    id: str
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


class DocumentLoader:
    """Loads course documents before chunking and indexing."""

    def load_from_path(self, path: Path) -> list[CourseDocument]:
        raise NotImplementedError("Document loading is not implemented yet.")

    def load_for_course(self, course_id: str) -> list[CourseDocument]:
        raise NotImplementedError("Course document loading is not implemented yet.")
