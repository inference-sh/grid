import os
import tempfile
import base64
import logging
import mimetypes
from email import encoders
from email.mime.base import MIMEBase
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, function
from pydantic import Field
from typing import List, Optional

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build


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


# --- list_messages ---

class ListMessagesInput(BaseAppInput):
    query: str = Field(default="", description="Gmail search query (e.g. 'is:unread', 'from:alice@example.com')")
    max_results: int = Field(default=10, description="Maximum number of messages to return", ge=1, le=100)


class MessageSummary(BaseAppOutput):
    id: str = Field(description="Message ID")
    thread_id: str = Field(description="Thread ID")
    subject: str = Field(default="", description="Email subject")
    sender: str = Field(default="", description="From address")
    date: str = Field(default="", description="Date header")
    snippet: str = Field(default="", description="Short snippet of the message")


class ListMessagesOutput(BaseAppOutput):
    messages: List[MessageSummary] = Field(default_factory=list, description="List of message summaries")


# --- get_message ---

class GetMessageInput(BaseAppInput):
    message_id: str = Field(description="The ID of the message to retrieve")


class AttachmentInfo(BaseAppOutput):
    attachment_id: str = Field(description="Attachment ID, for get_attachment")
    filename: str = Field(default="", description="File name")
    mime_type: str = Field(default="", description="MIME type")
    size: int = Field(default=0, description="Size in bytes")


class GetMessageOutput(BaseAppOutput):
    id: str = Field(description="Message ID")
    thread_id: str = Field(description="Thread ID")
    subject: str = Field(default="", description="Email subject")
    sender: str = Field(default="", description="From address")
    to: str = Field(default="", description="To address")
    date: str = Field(default="", description="Date header")
    body: str = Field(default="", description="Message body text")
    labels: List[str] = Field(default_factory=list, description="Label IDs on this message")
    attachments: List[AttachmentInfo] = Field(default_factory=list, description="Files attached to the message; download one with get_attachment")


# --- get_attachment ---

class GetAttachmentInput(BaseAppInput):
    message_id: str = Field(description="The ID of the message the attachment is on")
    attachment_id: str = Field(description="The attachment ID, from get_message's attachments")


class GetAttachmentOutput(BaseAppOutput):
    file: File = Field(description="The attachment's content")
    filename: str = Field(default="", description="File name")
    mime_type: str = Field(default="", description="MIME type")


# --- send_message ---

class SendMessageInput(BaseAppInput):
    to: str = Field(description="Recipient email address")
    subject: str = Field(description="Email subject")
    body: str = Field(description="Email body (plain text)")
    cc: str = Field(default="", description="CC recipients (comma-separated)")
    bcc: str = Field(default="", description="BCC recipients (comma-separated)")
    attachments: List[File] = Field(default_factory=list, description="Files to attach")


class SendMessageOutput(BaseAppOutput):
    id: str = Field(description="Sent message ID")
    thread_id: str = Field(description="Thread ID of sent message")


# --- create_draft ---

class CreateDraftInput(BaseAppInput):
    to: str = Field(description="Recipient email address")
    subject: str = Field(description="Email subject")
    body: str = Field(description="Email body (plain text)")
    cc: str = Field(default="", description="CC recipients (comma-separated)")
    bcc: str = Field(default="", description="BCC recipients (comma-separated)")
    attachments: List[File] = Field(default_factory=list, description="Files to attach")


class CreateDraftOutput(BaseAppOutput):
    id: str = Field(description="Draft ID")
    message_id: str = Field(description="Message ID of the draft")


# --- modify_message ---

class ModifyMessageInput(BaseAppInput):
    message_id: str = Field(description="The ID of the message to modify")
    add_labels: List[str] = Field(default_factory=list, description="Label IDs to add")
    remove_labels: List[str] = Field(default_factory=list, description="Label IDs to remove")


class ModifyMessageOutput(BaseAppOutput):
    id: str = Field(description="Message ID")
    labels: List[str] = Field(default_factory=list, description="Updated label IDs")


# --- list_labels ---

class ListLabelsInput(BaseAppInput):
    pass


class LabelInfo(BaseAppOutput):
    id: str = Field(description="Label ID")
    name: str = Field(description="Label name")
    type: str = Field(default="", description="Label type (system or user)")


class ListLabelsOutput(BaseAppOutput):
    labels: List[LabelInfo] = Field(default_factory=list, description="List of labels")


# --- Helpers ---

def _get_header(headers: list, name: str) -> str:
    for h in headers:
        if h.get("name", "").lower() == name.lower():
            return h.get("value", "")
    return ""


def _decode_body(payload: dict) -> str:
    """Extract plain text body from message payload."""
    # Direct body on the payload
    if payload.get("body", {}).get("data"):
        return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")

    # Multipart: look for text/plain first, then text/html
    parts = payload.get("parts", [])
    for mime_type in ["text/plain", "text/html"]:
        for part in parts:
            if part.get("mimeType") == mime_type and part.get("body", {}).get("data"):
                return base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="replace")
            # Nested multipart
            for sub in part.get("parts", []):
                if sub.get("mimeType") == mime_type and sub.get("body", {}).get("data"):
                    return base64.urlsafe_b64decode(sub["body"]["data"]).decode("utf-8", errors="replace")

    return ""


def _attachments(payload: dict) -> List[AttachmentInfo]:
    """Every part with a file name and an attachment ID, at any depth."""
    out: List[AttachmentInfo] = []
    stack = [payload]
    while stack:
        part = stack.pop(0)
        body = part.get("body", {})
        if part.get("filename") and body.get("attachmentId"):
            out.append(AttachmentInfo(
                attachment_id=body["attachmentId"],
                filename=part["filename"],
                mime_type=part.get("mimeType", ""),
                size=body.get("size", 0),
            ))
        stack.extend(part.get("parts", []))
    return out


# Gmail refuses a message over 35 MB, counted on the RFC 822 message with its
# attachments base64-encoded (about 25 MB of files).
GMAIL_MAX_MESSAGE_BYTES = 35 * 1024 * 1024


def _mb(n: int) -> str:
    return "%.1f MB" % (n / (1024 * 1024))


def _attachment_name(f: File) -> str:
    """The original file name: File.filename, else the local path's, else the URL's."""
    for candidate in (f.filename, f.path, f.uri):
        if candidate:
            name = os.path.basename(str(candidate).split("?", 1)[0])
            if name:
                return name
    return "attachment"


def _build_mime_message(to: str, subject: str, body: str, cc: str = "", bcc: str = "",
                        attachments: Optional[List[File]] = None) -> str:
    """Build a MIME message and return base64url-encoded raw string."""
    attachments = attachments or []
    message = MIMEMultipart()
    message["to"] = to
    message["subject"] = subject
    if cc:
        message["cc"] = cc
    if bcc:
        message["bcc"] = bcc
    message.attach(MIMEText(body, "plain"))

    total = 0
    for f in attachments:
        if not f.path or not os.path.exists(f.path):
            raise ValueError(f"Attachment could not be read: {f.uri or f.path or 'unknown file'}")
        total += os.path.getsize(f.path)
        # Base64 makes the encoded message at least a third larger than the
        # files, so refuse before reading them all into memory.
        if total > GMAIL_MAX_MESSAGE_BYTES:
            raise ValueError(
                f"Attachments total {_mb(total)} before encoding, over Gmail's "
                f"{_mb(GMAIL_MAX_MESSAGE_BYTES)} message limit."
            )
        filename = _attachment_name(f)
        mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        maintype, subtype = mime_type.split("/", 1)
        with open(f.path, "rb") as fh:
            data = fh.read()
        part = MIMEBase(maintype, subtype)
        part.set_payload(data)
        encoders.encode_base64(part)
        part.add_header("Content-Disposition", "attachment", filename=filename)
        message.attach(part)

    mime_bytes = message.as_bytes()
    if len(mime_bytes) > GMAIL_MAX_MESSAGE_BYTES:
        raise ValueError(
            f"The encoded message is {_mb(len(mime_bytes))} ({len(attachments)} attachment(s), "
            f"{_mb(total)} of files), over Gmail's {_mb(GMAIL_MAX_MESSAGE_BYTES)} message limit. "
            f"Send fewer or smaller files."
        )
    return base64.urlsafe_b64encode(mime_bytes).decode("utf-8")


# --- App ---

def _build_service():
    """The gmail client, built per call: the gateway closes a sandbox's
    connections at each task's start, so one kept from an earlier task is
    dead (a write to it fails with EPIPE)."""
    token = os.environ.get("GOOGLE_OAUTH_ACCESS_TOKEN")
    if not token:
        raise ValueError("GOOGLE_OAUTH_ACCESS_TOKEN not found. Connect the Google integration in Settings.")
    return build("gmail", "v1", credentials=_GoogleToken(token=token))


class App(BaseApp):

    async def setup(self):
        self.logger = logging.getLogger(__name__)

    @function(
        credentials=[{"key": "google.gmail.readonly"}],
        annotations={"title": "List messages", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    )
    async def list_messages(self, input_data: ListMessagesInput) -> ListMessagesOutput:
        """List Gmail messages matching a query."""
        service = _build_service()
        self.logger.info(f"Listing messages with query='{input_data.query}' max_results={input_data.max_results}")

        results = service.users().messages().list(
            userId="me",
            q=input_data.query or None,
            maxResults=input_data.max_results,
        ).execute()

        message_ids = results.get("messages", [])
        summaries = []

        for msg_ref in message_ids:
            msg = service.users().messages().get(
                userId="me",
                id=msg_ref["id"],
                format="metadata",
                metadataHeaders=["Subject", "From", "Date"],
            ).execute()

            headers = msg.get("payload", {}).get("headers", [])
            summaries.append(MessageSummary(
                id=msg["id"],
                thread_id=msg.get("threadId", ""),
                subject=_get_header(headers, "Subject"),
                sender=_get_header(headers, "From"),
                date=_get_header(headers, "Date"),
                snippet=msg.get("snippet", ""),
            ))

        self.logger.info(f"Found {len(summaries)} messages")
        return ListMessagesOutput(messages=summaries)

    @function(
        credentials=[{"key": "google.gmail.readonly"}],
        annotations={"title": "Get message", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    )
    async def get_message(self, input_data: GetMessageInput) -> GetMessageOutput:
        """Get a single Gmail message with full body."""
        service = _build_service()
        self.logger.info(f"Getting message id={input_data.message_id}")

        msg = service.users().messages().get(
            userId="me",
            id=input_data.message_id,
            format="full",
        ).execute()

        payload = msg.get("payload", {})
        headers = payload.get("headers", [])

        return GetMessageOutput(
            id=msg["id"],
            thread_id=msg.get("threadId", ""),
            subject=_get_header(headers, "Subject"),
            sender=_get_header(headers, "From"),
            to=_get_header(headers, "To"),
            date=_get_header(headers, "Date"),
            body=_decode_body(payload),
            labels=msg.get("labelIds", []),
            attachments=_attachments(payload),
        )

    @function(
        credentials=[{"key": "google.gmail.readonly"}],
        annotations={"title": "Download attachment", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    )
    async def get_attachment(self, input_data: GetAttachmentInput) -> GetAttachmentOutput:
        """Download a file attached to a Gmail message."""
        service = _build_service()
        self.logger.info(f"Getting attachment from message id={input_data.message_id}")

        msg = service.users().messages().get(
            userId="me",
            id=input_data.message_id,
            format="full",
        ).execute()
        # Gmail gives an attachment a new ID on every read, so match it by
        # ID first and fall back to the only attachment when there is one.
        found = _attachments(msg.get("payload", {}))
        info = next((a for a in found if a.attachment_id == input_data.attachment_id), None)
        if info is None and len(found) == 1:
            info = found[0]
        attachment_id = info.attachment_id if info else input_data.attachment_id

        data = service.users().messages().attachments().get(
            userId="me",
            messageId=input_data.message_id,
            id=attachment_id,
        ).execute().get("data", "")

        filename = os.path.basename((info.filename if info else "") or "attachment")
        path = os.path.join(tempfile.mkdtemp(), filename)
        with open(path, "wb") as fh:
            fh.write(base64.urlsafe_b64decode(data))

        self.logger.info(f"Attachment saved to {path}")
        return GetAttachmentOutput(
            file=File(path=path),
            filename=filename,
            mime_type=info.mime_type if info else "",
        )

    @function(
        credentials=[{"key": "google.gmail.send"}],
        annotations={"title": "Send email", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    )
    async def send_message(self, input_data: SendMessageInput) -> SendMessageOutput:
        """Send an email via Gmail."""
        service = _build_service()
        self.logger.info(f"Sending message to={input_data.to} subject='{input_data.subject}' attachments={len(input_data.attachments)}")

        raw = _build_mime_message(
            to=input_data.to,
            subject=input_data.subject,
            body=input_data.body,
            cc=input_data.cc,
            bcc=input_data.bcc,
            attachments=input_data.attachments,
        )

        result = service.users().messages().send(
            userId="me",
            body={"raw": raw},
        ).execute()

        self.logger.info(f"Message sent id={result['id']}")
        return SendMessageOutput(
            id=result["id"],
            thread_id=result.get("threadId", ""),
        )

    @function(
        credentials=[{"key": "google.gmail.compose"}],
        annotations={"title": "Create draft", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    )
    async def create_draft(self, input_data: CreateDraftInput) -> CreateDraftOutput:
        """Create a draft email in Gmail."""
        service = _build_service()
        self.logger.info(f"Creating draft to={input_data.to} subject='{input_data.subject}' attachments={len(input_data.attachments)}")

        raw = _build_mime_message(
            to=input_data.to,
            subject=input_data.subject,
            body=input_data.body,
            cc=input_data.cc,
            bcc=input_data.bcc,
            attachments=input_data.attachments,
        )

        result = service.users().drafts().create(
            userId="me",
            body={"message": {"raw": raw}},
        ).execute()

        self.logger.info(f"Draft created id={result['id']}")
        return CreateDraftOutput(
            id=result["id"],
            message_id=result.get("message", {}).get("id", ""),
        )

    @function(
        credentials=[{"key": "google.gmail.modify"}],
        annotations={"title": "Modify message labels", "readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": True},
    )
    async def modify_message(self, input_data: ModifyMessageInput) -> ModifyMessageOutput:
        """Add or remove labels on a Gmail message."""
        service = _build_service()
        self.logger.info(
            f"Modifying message id={input_data.message_id} "
            f"add={input_data.add_labels} remove={input_data.remove_labels}"
        )

        result = service.users().messages().modify(
            userId="me",
            id=input_data.message_id,
            body={
                "addLabelIds": input_data.add_labels,
                "removeLabelIds": input_data.remove_labels,
            },
        ).execute()

        self.logger.info(f"Message modified id={result['id']} labels={result.get('labelIds', [])}")
        return ModifyMessageOutput(
            id=result["id"],
            labels=result.get("labelIds", []),
        )

    @function(
        credentials=[{"key": "google.gmail.labels"}],
        annotations={"title": "List labels", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    )
    async def list_labels(self, input_data: ListLabelsInput) -> ListLabelsOutput:
        """List all Gmail labels."""
        service = _build_service()
        self.logger.info("Listing labels")

        results = service.users().labels().list(userId="me").execute()
        labels = results.get("labels", [])

        label_list = [
            LabelInfo(
                id=label["id"],
                name=label.get("name", ""),
                type=label.get("type", ""),
            )
            for label in labels
        ]

        self.logger.info(f"Found {len(label_list)} labels")
        return ListLabelsOutput(labels=label_list)

    async def unload(self):
        """Cleanup resources."""
