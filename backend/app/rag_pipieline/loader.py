from pathlib import Path

from app.rag_pipieline.models import CourseDocument, Page


class DocumentLoader:
    """Loads course documents before chunking and indexing."""

    def load_from_path(self, path: Path) -> list[CourseDocument]:
        resolved_path = Path(path).expanduser().resolve()

        if resolved_path.is_dir():
            return [
                self.load_pdf(pdf_path)
                for pdf_path in sorted(resolved_path.glob("*.pdf"))
            ]

        return [self.load_pdf(resolved_path)]

    def load_pdf(
        self,
        path: Path,
        document_id: str | None = None,
        course_id: str | None = None,
    ) -> CourseDocument:
        resolved_path = Path(path).expanduser().resolve()

        if not resolved_path.exists():
            raise FileNotFoundError(f"PDF not found: {resolved_path}")

        if resolved_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a PDF file, got: {resolved_path}")

        try:
            import pymupdf
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "PyMuPDF is required to load PDFs. Install backend requirements first."
            ) from exc

        with pymupdf.open(str(resolved_path)) as pdf:
            pdf_metadata = dict(pdf.metadata or {})
            title = pdf_metadata.get("title") or resolved_path.stem
            pages = [
                Page(
                    page_number=page_index,
                    text=page.get_text("text").strip(),
                    metadata={
                        "source": str(resolved_path),
                        "page_label": page.get_label() or str(page_index),
                    },
                )
                for page_index, page in enumerate(pdf, start=1)
            ]

        metadata = {
            "source": str(resolved_path),
            "file_name": resolved_path.name,
            "page_count": len(pages),
            **pdf_metadata,
        }
        if course_id:
            metadata["course_id"] = course_id

        return CourseDocument(
            id=document_id or resolved_path.stem,
            title=title,
            pages=pages,
            metadata=metadata,
        )

    def load_for_course(self, course_id: str) -> list[CourseDocument]:
        raise NotImplementedError("Course document loading is not implemented yet.")
