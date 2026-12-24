from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File
from pydantic import Field, model_validator
from typing import Literal, Optional
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from playwright.async_api import TimeoutError as PlaywrightTimeout, async_playwright

# How long wait_until=networkidle waits once a page has loaded. A page that
# never goes quiet (a poll, a stream) is captured as it is then.
NETWORK_IDLE_MS = 10_000

class AppInput(BaseAppInput):
    html_content: Optional[str] = Field(default=None, description="The HTML string to render. Give this or url")
    url: Optional[str] = Field(
        default=None,
        description="The address of a page to open and render, http or https. Use it when the page loads files by relative address, which HTML given as a string cannot"
    )
    width: int = Field(default=800, description="Viewport width in pixels")
    height: int = Field(default=600, description="Viewport height in pixels")
    output_format: Literal["jpeg", "png"] = Field(
        default="png", 
        description="Output image format (jpeg or png)"
    )
    full_page: bool = Field(
        default=True,
        description="Capture the whole scrollable page; false captures only the width x height viewport"
    )
    quality: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="JPEG quality (1-100); ignored for png"
    )
    wait_until: Literal["load", "networkidle"] = Field(
        default="load",
        description="When to capture: after the load event and web fonts, or after the network has also been idle for 500 ms, waiting at most 10 seconds (for pages that fetch content after load)"
    )

    @model_validator(mode="after")
    def one_source(self):
        if (self.html_content is None) == (self.url is None):
            raise ValueError("give either html_content or url")
        # file: would read the container's own files.
        if self.url is not None:
            parts = urlsplit(self.url)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise ValueError("url must be an http or https address")
        return self

class AppOutput(BaseAppOutput):
    image: File = Field(description="The rendered image file")

class App(BaseApp):
    async def setup(self, metadata):
        """Initialize Playwright resources."""

        self.playwright = await async_playwright().start()
        # With Chromium's sandbox: inf.yml declares sandbox.user_namespaces,
        # which it needs in the container. An engine or host that does not
        # allow user namespaces fails the launch; then run without it, loudly.
        try:
            self.browser = await self.playwright.chromium.launch(
                executable_path='/usr/bin/chromium',
                chromium_sandbox=True,
            )
        except Exception as e:
            first = str(e).splitlines()[0] if str(e) else type(e).__name__
            print(
                f"[html-to-image] WARNING: Chromium could not start with its sandbox ({first}); "
                "running it with --no-sandbox. The engine or host does not allow user namespaces.",
                file=sys.stderr, flush=True,
            )
            self.browser = await self.playwright.chromium.launch(
                args=['--no-sandbox'],
                executable_path='/usr/bin/chromium'
            )

    async def run(self, input_data: AppInput, metadata) -> AppOutput:
        """Convert HTML to image using Playwright."""
        with tempfile.NamedTemporaryFile(
            suffix=f'.{input_data.output_format}',
            delete=False
        ) as tmp:
            output_path = tmp.name

        # Isolated context per run
        context = await self.browser.new_context(viewport={
            "width": input_data.width,
            "height": input_data.height
        })
        try:
            page = await context.new_page()

            if input_data.url is not None:
                response = await page.goto(input_data.url, wait_until="load")
                # An error page is not the page that was asked for. The
                # address may carry a credential, so it is not in the message.
                if response is None or not response.ok:
                    raise ValueError(f"the page answered {response.status if response else 'nothing'}")
            else:
                await page.set_content(input_data.html_content, wait_until="load")
            if input_data.wait_until == "networkidle":
                try:
                    await page.wait_for_load_state("networkidle", timeout=NETWORK_IDLE_MS)
                except PlaywrightTimeout:
                    pass
            await page.evaluate("document.fonts.ready.then(() => undefined)")
            if input_data.url is None:
                # Ensure body fills viewport
                await page.add_style_tag(content="html,body{margin:0;padding:0;height:100%;min-height:100%;}")

            shot = {"path": output_path, "type": input_data.output_format, "full_page": input_data.full_page}
            if input_data.output_format == "jpeg" and input_data.quality is not None:
                shot["quality"] = input_data.quality
            await page.screenshot(**shot)

            return AppOutput(image=File(path=output_path))

        except Exception as e:
            Path(output_path).unlink(missing_ok=True)
            message = str(e)
            if input_data.url is not None:
                message = message.replace(input_data.url, "the page")
            raise ValueError(f"Failed to convert HTML to image: {message}")
        finally:
            await context.close()

    async def unload(self):
        """Clean up Playwright resources."""
        if hasattr(self, 'browser'):
            await self.browser.close()
        if hasattr(self, 'playwright'):
            await self.playwright.stop()
