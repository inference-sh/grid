import os
import io
import logging
from typing import List, Optional
from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, function
from pydantic import Field
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload


class GoogleLoginRejected(Exception):
    """Google refused the access token: the user removed our access, or the
    token died early. The platform reads error_code, refreshes the login and
    runs the call again, or asks the user to reconnect Google."""

    error_code = "credential_rejected"


class _GoogleToken(Credentials):
    """The access token the platform gave this task. The app holds no refresh
    token, so when Google rejects the token it reports that instead of
    trying to refresh it."""

    def refresh(self, request):
        raise GoogleLoginRejected(
            "Google rejected the login: access was removed or the token expired. Reconnect Google."
        )


# --- Google Docs export mime type mapping ---
EXPORT_MIME_TYPES = {
    "application/vnd.google-apps.document": "application/pdf",
    "application/vnd.google-apps.spreadsheet": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.google-apps.presentation": "application/pdf",
    "application/vnd.google-apps.drawing": "image/png",
}


def _escape(value: str) -> str:
    """Escape a value for a single-quoted Drive query string."""
    return value.replace("\\", "\\\\").replace("'", "\\'")


# --- Input / Output models ---

class ListFilesInput(BaseAppInput):
    query: str = Field(default="", description="Drive search query (uses Drive query syntax)")
    max_results: int = Field(default=100, ge=1, le=1000, description="Maximum number of files to return per page")
    folder_id: str = Field(default="", description="Restrict listing to this folder ID")
    page_token: str = Field(default="", description="next_page_token from a previous call, to get the next page")
    include_trashed: bool = Field(default=False, description="Include files in the trash")


class FileInfo(BaseAppOutput):
    id: str = Field(description="File ID")
    name: str = Field(description="File name")
    mime_type: str = Field(default="", description="MIME type")
    size: Optional[str] = Field(None, description="File size in bytes")
    modified_time: Optional[str] = Field(None, description="Last modified timestamp")
    web_view_link: Optional[str] = Field(None, description="Link to view the file in Drive")


class ListFilesOutput(BaseAppOutput):
    files: List[FileInfo] = Field(description="List of matching files, newest modified first")
    next_page_token: Optional[str] = Field(None, description="Set when more files exist; pass it as page_token to get them")


class GetFileInput(BaseAppInput):
    file_id: str = Field(description="The ID of the file to retrieve metadata for")


class GetFileOutput(BaseAppOutput):
    id: str = Field(description="File ID")
    name: str = Field(description="File name")
    mime_type: str = Field(default="", description="MIME type")
    size: Optional[str] = Field(None, description="File size in bytes")
    modified_time: Optional[str] = Field(None, description="Last modified timestamp")
    web_view_link: Optional[str] = Field(None, description="Link to view the file in Drive")
    parents: Optional[List[str]] = Field(None, description="Parent folder IDs")


class DownloadFileInput(BaseAppInput):
    file_id: str = Field(description="The ID of the file to download")


class DownloadFileOutput(BaseAppOutput):
    file: File = Field(description="The downloaded file content")


class UploadFileInput(BaseAppInput):
    file: File = Field(description="The file to upload")
    name: str = Field(default="", description="Name for the uploaded file (defaults to original filename)")
    folder_id: str = Field(default="", description="Parent folder ID to upload into")
    mime_type: str = Field(default="", description="MIME type override for the uploaded file")


class UploadFileOutput(BaseAppOutput):
    id: str = Field(description="ID of the uploaded file")
    name: str = Field(description="Name of the uploaded file")
    web_view_link: Optional[str] = Field(None, description="Link to view the file in Drive")


class CreateFolderInput(BaseAppInput):
    name: str = Field(description="Name for the new folder")
    parent_id: str = Field(default="", description="Parent folder ID")


class CreateFolderOutput(BaseAppOutput):
    id: str = Field(description="ID of the created folder")
    name: str = Field(description="Name of the created folder")
    web_view_link: Optional[str] = Field(None, description="Link to view the folder in Drive")


class DeleteFileInput(BaseAppInput):
    file_id: str = Field(description="The ID of the file to delete")


class DeleteFileOutput(BaseAppOutput):
    success: bool = Field(description="Whether the deletion succeeded")


class UpdateFileInput(BaseAppInput):
    file_id: str = Field(description="The ID of the file or folder to rename or move")
    name: str = Field(default="", description="New name (empty keeps the current name)")
    folder_id: str = Field(default="", description="Move into this folder ID (empty keeps the current folder)")


class UpdateFileOutput(BaseAppOutput):
    id: str = Field(description="File ID")
    name: str = Field(description="File name after the update")
    parents: Optional[List[str]] = Field(None, description="Parent folder IDs after the update")
    web_view_link: Optional[str] = Field(None, description="Link to view the file in Drive")


class SearchFilesInput(BaseAppInput):
    query: str = Field(description="Full-text search query")
    max_results: int = Field(default=100, ge=1, le=1000, description="Maximum number of results per page")
    page_token: str = Field(default="", description="next_page_token from a previous call, to get the next page")


class SearchFilesOutput(BaseAppOutput):
    files: List[FileInfo] = Field(description="List of matching files, most relevant first")
    next_page_token: Optional[str] = Field(None, description="Set when more results exist; pass it as page_token to get them")


# --- App ---

def _build_service():
    """The drive client, built per call: the gateway closes a sandbox's
    connections at each task's start, so one kept from an earlier task is
    dead (a write to it fails with EPIPE)."""
    token = os.environ.get("GOOGLE_OAUTH_ACCESS_TOKEN")
    if not token:
        raise ValueError("GOOGLE_OAUTH_ACCESS_TOKEN not found. Connect the Google integration in Settings.")
    return build("drive", "v3", credentials=_GoogleToken(token=token))


class App(BaseApp):

    async def setup(self):
        self.logger = logging.getLogger(__name__)

    def _file_fields(self, extra: str = "") -> str:
        base = "id, name, mimeType, size, modifiedTime, webViewLink"
        if extra:
            base += f", {extra}"
        return base

    def _to_file_info(self, f: dict) -> FileInfo:
        return FileInfo(
            id=f["id"],
            name=f["name"],
            mime_type=f.get("mimeType", ""),
            size=f.get("size"),
            modified_time=f.get("modifiedTime"),
            web_view_link=f.get("webViewLink"),
        )

    # --- list_files ---
    @function(
        credentials=[{"key": "google.drive.metadata.readonly"}],
        annotations={"title": "List files", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    )
    async def list_files(self, input_data: ListFilesInput) -> ListFilesOutput:
        service = _build_service()
        self.logger.info(f"Listing files: query={input_data.query!r}, folder_id={input_data.folder_id!r}, max={input_data.max_results}")

        q_parts = []
        if input_data.folder_id:
            q_parts.append(f"'{_escape(input_data.folder_id)}' in parents")
        if input_data.query:
            q_parts.append(f"({input_data.query})")
        if not input_data.include_trashed:
            q_parts.append("trashed = false")
        q = " and ".join(q_parts)

        params = dict(
            q=q,
            pageSize=input_data.max_results,
            fields=f"nextPageToken, files({self._file_fields()})",
        )
        # Drive refuses orderBy on fullText queries; those come back by relevance.
        if "fullText" not in input_data.query:
            params["orderBy"] = "modifiedTime desc"
        if input_data.page_token:
            params["pageToken"] = input_data.page_token
        results = service.files().list(**params).execute()

        files = [self._to_file_info(f) for f in results.get("files", [])]
        self.logger.info(f"Found {len(files)} files, more={bool(results.get('nextPageToken'))}")
        return ListFilesOutput(files=files, next_page_token=results.get("nextPageToken"))

    # --- get_file ---
    @function(
        credentials=[{"key": "google.drive.metadata.readonly"}],
        annotations={"title": "Get file metadata", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    )
    async def get_file(self, input_data: GetFileInput) -> GetFileOutput:
        service = _build_service()
        self.logger.info(f"Getting file metadata: {input_data.file_id}")

        f = (
            service.files()
            .get(fileId=input_data.file_id, fields=self._file_fields("parents"))
            .execute()
        )

        return GetFileOutput(
            id=f["id"],
            name=f["name"],
            mime_type=f.get("mimeType", ""),
            size=f.get("size"),
            modified_time=f.get("modifiedTime"),
            web_view_link=f.get("webViewLink"),
            parents=f.get("parents"),
        )

    # --- download_file ---
    @function(
        credentials=[{"key": "google.drive.readonly"}],
        annotations={"title": "Download file", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    )
    async def download_file(self, input_data: DownloadFileInput) -> DownloadFileOutput:
        service = _build_service()
        self.logger.info(f"Downloading file: {input_data.file_id}")

        # Get file metadata first to determine name and type
        meta = (
            service.files()
            .get(fileId=input_data.file_id, fields="id, name, mimeType")
            .execute()
        )
        file_name = meta["name"]
        mime_type = meta.get("mimeType", "")

        output_path = f"/tmp/{file_name}"

        # Google Workspace files need export, regular files use get_media
        if mime_type in EXPORT_MIME_TYPES:
            export_mime = EXPORT_MIME_TYPES[mime_type]
            self.logger.info(f"Exporting Google Workspace file as {export_mime}")
            request = service.files().export_media(
                fileId=input_data.file_id, mimeType=export_mime
            )
            # Adjust extension for exported files
            ext_map = {
                "application/pdf": ".pdf",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
                "image/png": ".png",
            }
            ext = ext_map.get(export_mime, "")
            if ext and not output_path.endswith(ext):
                output_path += ext
        else:
            request = service.files().get_media(fileId=input_data.file_id)

        fh = io.FileIO(output_path, "wb")
        downloader = MediaIoBaseDownload(fh, request)

        done = False
        while not done:
            _, done = downloader.next_chunk()
        fh.close()

        self.logger.info(f"File downloaded to {output_path}")
        return DownloadFileOutput(file=File(path=output_path))

    # --- upload_file ---
    @function(
        credentials=[{"key": "google.drive.file"}],
        annotations={"title": "Upload file", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    )
    async def upload_file(self, input_data: UploadFileInput) -> UploadFileOutput:
        service = _build_service()
        file_name = input_data.name or os.path.basename(input_data.file.path)
        self.logger.info(f"Uploading file: {file_name}")

        file_metadata = {"name": file_name}
        if input_data.folder_id:
            file_metadata["parents"] = [input_data.folder_id]

        mime_type = input_data.mime_type or input_data.file.content_type or "application/octet-stream"
        media = MediaFileUpload(input_data.file.path, mimetype=mime_type, resumable=True)

        result = (
            service.files()
            .create(body=file_metadata, media_body=media, fields="id, name, webViewLink")
            .execute()
        )

        self.logger.info(f"Uploaded file: id={result['id']}, name={result['name']}")
        return UploadFileOutput(
            id=result["id"],
            name=result["name"],
            web_view_link=result.get("webViewLink"),
        )

    # --- create_folder ---
    @function(
        credentials=[{"key": "google.drive.file"}],
        annotations={"title": "Create folder", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    )
    async def create_folder(self, input_data: CreateFolderInput) -> CreateFolderOutput:
        service = _build_service()
        self.logger.info(f"Creating folder: {input_data.name}")

        file_metadata = {
            "name": input_data.name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        if input_data.parent_id:
            file_metadata["parents"] = [input_data.parent_id]

        result = (
            service.files()
            .create(body=file_metadata, fields="id, name, webViewLink")
            .execute()
        )

        self.logger.info(f"Created folder: id={result['id']}, name={result['name']}")
        return CreateFolderOutput(
            id=result["id"],
            name=result["name"],
            web_view_link=result.get("webViewLink"),
        )

    # --- delete_file ---
    @function(
        credentials=[{"key": "google.drive"}],
        annotations={"title": "Delete file", "readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": True},
    )
    async def delete_file(self, input_data: DeleteFileInput) -> DeleteFileOutput:
        service = _build_service()
        self.logger.info(f"Deleting file: {input_data.file_id}")

        service.files().delete(fileId=input_data.file_id).execute()

        self.logger.info(f"Deleted file: {input_data.file_id}")
        return DeleteFileOutput(success=True)

    # --- update_file ---
    @function(
        credentials=[{"key": "google.drive"}],
        annotations={"title": "Rename or move file", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    )
    async def update_file(self, input_data: UpdateFileInput) -> UpdateFileOutput:
        """Rename a file or folder, move it to another folder, or both."""
        service = _build_service()
        self.logger.info(f"Updating file: {input_data.file_id}, name={input_data.name!r}, folder_id={input_data.folder_id!r}")
        if not input_data.name and not input_data.folder_id:
            raise ValueError("give a new name, a folder_id to move into, or both")

        params = dict(fileId=input_data.file_id, fields=self._file_fields("parents"))
        if input_data.name:
            params["body"] = {"name": input_data.name}
        if input_data.folder_id:
            current = service.files().get(fileId=input_data.file_id, fields="parents").execute()
            params["addParents"] = input_data.folder_id
            params["removeParents"] = ",".join(p for p in current.get("parents", []) if p != input_data.folder_id)
        f = service.files().update(**params).execute()

        self.logger.info(f"Updated file: {f['id']} -> {f['name']}")
        return UpdateFileOutput(
            id=f["id"],
            name=f["name"],
            parents=f.get("parents"),
            web_view_link=f.get("webViewLink"),
        )

    # --- search_files ---
    @function(
        credentials=[{"key": "google.drive.metadata.readonly"}],
        annotations={"title": "Search files", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    )
    async def search_files(self, input_data: SearchFilesInput) -> SearchFilesOutput:
        service = _build_service()
        self.logger.info(f"Searching files: query={input_data.query!r}, max={input_data.max_results}")

        params = dict(
            q=f"fullText contains '{_escape(input_data.query)}' and trashed = false",
            pageSize=input_data.max_results,
            fields=f"nextPageToken, files({self._file_fields()})",
        )
        if input_data.page_token:
            params["pageToken"] = input_data.page_token
        results = service.files().list(**params).execute()

        files = [self._to_file_info(f) for f in results.get("files", [])]
        self.logger.info(f"Search returned {len(files)} files, more={bool(results.get('nextPageToken'))}")
        return SearchFilesOutput(files=files, next_page_token=results.get("nextPageToken"))
