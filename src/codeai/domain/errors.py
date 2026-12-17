"""Application error types.

A small hierarchy of named errors. Callers catch the specific type they can
handle, and the API layer maps each type to the right HTTP status code.
"""


class CodeAIError(Exception):
    """Base class for all errors raised by this application."""


class IngestionError(CodeAIError):
    """Something went wrong while ingesting a repository."""


class InvalidRepoSourceError(IngestionError):
    """The user's input is not a valid GitHub URL or existing folder."""


class RepoFetchError(IngestionError):
    """Git could not clone, update, or inspect the repository."""


class RepoTooLargeError(IngestionError):
    """The repository exceeds a configured safety limit."""


class RepositoryNotFoundError(CodeAIError):
    """No repository with this id has been ingested."""


class RepositoryNotReadyError(CodeAIError):
    """The repository exists but cannot be queried yet (ingesting, or failed)."""

    def __init__(self, repo_id: str, status: str) -> None:
        super().__init__(f"repository {repo_id} is {status}, not ready")
        self.repo_id = repo_id
        self.status = status
