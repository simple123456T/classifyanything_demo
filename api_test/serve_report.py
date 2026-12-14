"""Serve the api_test dashboard and forward evaluation requests to the local API.

The generated benchmark report also opens directly from disk. The dataset
evaluation requires this server so uploads can reach the local classifier.
"""

from __future__ import annotations

import argparse
import functools
import http.client
import http.server
import hmac
import ipaddress
import json
import secrets
import time
import tomllib
import webbrowser
from pathlib import Path
from urllib.parse import quote, urlencode

REPORT_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 22 * 1024 * 1024  # 20 MiB image plus multipart fields
PREPARE_PATH = "/evaluation-api/prepare-labels"
DEVICE_PATH = "/evaluation-api/device"
CLASSIFY_PATH = "/evaluation-api/classify"
GALLERY_PATH = "/evaluation-api/gallery"
URL_PATH = "/evaluation-api/classify-url"
GALLERY_CONFIG = REPORT_DIR.parent / "configs" / "gallery.local.toml"
SIGNING_KEY = secrets.token_bytes(32)


def image_url(local_ip: str, path: str) -> str:
    address = ipaddress.ip_address(local_ip.strip())
    host = f"[{address}]" if address.version == 6 else str(address)
    path = path.replace("\\", "/").lstrip("/")
    if not path.strip() or any(part in {".", ".."} for part in path.split("/")):
        raise ValueError("Invalid file path")
    return f"http://{host}:89/file/{quote(path, safe='/')}"


def image_signature(url: str) -> str:
    return hmac.digest(SIGNING_KEY, url.encode(), "sha256").hex()


def query_gallery(config_path: Path, gallery_id: str) -> dict:
    try:
        with config_path.open("rb") as stream:
            config = tomllib.load(stream)["clickhouse"]
        connection = http.client.HTTPConnection(config["host"], int(config["port"]), timeout=30)
        headers = {"X-ClickHouse-User": config["username"], "X-ClickHouse-Key": config["password"]}
        params = urlencode({"database": config["database"], "param_gallery_id": gallery_id,
                            "readonly": 1})
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("请检查工作台的 ClickHouse 配置文件。") from exc
    sql = ("SELECT local_ip, file_store_path FROM parse_gallery_file "
           "WHERE gallery_id = {gallery_id:String} FORMAT JSONEachRow")
    try:
        connection.request("POST", "/?" + params, sql, headers)
        response = connection.getresponse()
        if response.status != 200:
            raise OSError("ClickHouse query failed")
        images = []
        skipped = 0
        for line in response:
            row = json.loads(line)
            try:
                url = image_url(row["local_ip"], row["file_store_path"])
            except ValueError:
                skipped += 1
                continue
            images.append({"url": url, "path": row["file_store_path"], "signature": image_signature(url)})
        return {"images": images, "skipped": skipped}
    finally:
        connection.close()


class ReportHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 60
    _upstream: http.client.HTTPConnection | None = None
    _last_request = 0.0

    def finish(self) -> None:
        if self._upstream is not None:
            self._upstream.close()
        super().finish()

    def __init__(self, *args, api_port: int, gallery_config: Path = GALLERY_CONFIG, **kwargs) -> None:
        self.api_port = api_port
        self.gallery_config = gallery_config
        super().__init__(*args, **kwargs)

    def _reply(
        self, status: int, body: bytes, content_type: str = "application/json", *,
        reused: bool = False,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if reused:
                self.send_header("X-File-Result-Reused", "true")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # The browser can cancel an upload during evaluation.

    def _error(self, status: int, message: str) -> None:
        self.close_connection = True
        self._reply(status, json.dumps({"message": message}, ensure_ascii=False).encode("utf-8"))

    def _forward(self, path: str, body: bytes | None = None, *, timeout: int = 60) -> None:
        connection = self._upstream
        if connection is None or connection.timeout != timeout or time.monotonic() - self._last_request > 3:
            if connection is not None:
                connection.close()
            connection = http.client.HTTPConnection("127.0.0.1", self.api_port, timeout=timeout)
            self._upstream = connection
        headers = {"Content-Type": self.headers["Content-Type"]} if body is not None else {}
        try:
            connection.request(self.command, path, body=body, headers=headers)
            response = connection.getresponse()
            payload = response.read()
        except TimeoutError:
            self._error(504, "本地分类服务响应超时，请检查服务日志后重试。")
            return
        except (OSError, http.client.HTTPException):
            self._error(502, f"无法连接本地分类服务，请检查端口 {self.api_port} 的服务是否已启动。")
            return
        self._last_request = time.monotonic()
        self._reply(
            response.status, payload, response.getheader("Content-Type", "application/json"),
            reused=response.getheader("X-File-Result-Reused") == "true",
        )

    def do_GET(self) -> None:
        if self.path == "/evaluation-api/readyz":
            self._forward("/readyz")
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self.path not in (PREPARE_PATH, CLASSIFY_PATH, DEVICE_PATH, GALLERY_PATH, URL_PATH):
            self._error(404, "评测接口不存在。")
            return
        if self.headers.get("X-ClassifyAnything-Evaluation") != "1":
            self._error(403, "请从评测页面发起请求。")
            return
        if self.path == PREPARE_PATH:
            body = self._read_body("application/json", 1024 * 1024, "候选标签请求过大。")
            if body is not None:
                self._forward("/v1/classify/prepare-labels", body, timeout=180)
            return
        if self.path == DEVICE_PATH:
            body = self._read_body("application/json", 256, "设备切换请求过大。")
            if body is not None:
                self._switch_device(body)
            return
        if self.path in (GALLERY_PATH, URL_PATH):
            self._gallery_request()
            return
        body = self._read_body("multipart/form-data", MAX_UPLOAD_BYTES, "上传内容过大，单张图片上限为 20 MiB。")
        if body is not None:
            self._forward("/v1/classify/file", body)

    def _gallery_request(self) -> None:
        body = self._read_body("application/json", 1024 * 1024, "图库请求过大。")
        if body is None:
            return
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError
        except (ValueError, UnicodeError):
            self._error(400, "图库参数需要使用 JSON 对象。")
            return
        if self.path == URL_PATH:
            url = payload.get("image_url")
            signature = payload.pop("signature", "")
            if not (isinstance(url, str) and isinstance(signature, str) and signature.isascii()
                    and hmac.compare_digest(image_signature(url), signature)):
                self._error(400, "图片地址无效，请重新查询图库。")
                return
            self._forward("/v1/classify/url", json.dumps(payload).encode())
            return
        gallery_id = payload.get("gallery_id")
        if not isinstance(gallery_id, str) or not 0 < len(gallery_id.strip()) <= 256:
            self._error(400, "请输入有效的 gallery_id（最多 256 个字符）。")
            return
        try:
            result = query_gallery(self.gallery_config, gallery_id.strip())
        except (OSError, http.client.HTTPException, json.JSONDecodeError):
            self._error(502, "图库查询失败，请检查 ClickHouse 连接、账号和数据表。")
            return
        except ValueError as exc:
            self._error(500, str(exc))
            return
        self._reply(200, json.dumps(result, ensure_ascii=False).encode())

    def _read_body(self, content_type: str, max_size: int, limit_message: str) -> bytes | None:
        if self.headers.get_content_type() != content_type:
            self._error(415, "请求的内容类型无效。")
            return None
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size <= 0:
            self._error(400, "请求内容为空或长度无效。")
            return None
        if size > max_size:
            self._error(413, limit_message)
            return None
        body = self.rfile.read(size)
        if len(body) != size:
            self._error(400, "请求传输中断。")
            return None
        return body

    def _switch_device(self, body: bytes) -> None:
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError):
            self._error(400, "设备参数需要使用 JSON。")
            return
        device = payload.get("device") if isinstance(payload, dict) else None
        if device not in ("cpu", "cuda"):
            self._error(400, "设备仅支持 CPU 或 GPU（CUDA）。")
            return
        self._forward("/v1/runtime/device", json.dumps({"device": device}).encode("utf-8"), timeout=180)


class ReusableTCPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve api_test frontend report")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--api-port", type=int, default=8000, help="Local classification API port")
    parser.add_argument("--gallery-config", type=Path, default=GALLERY_CONFIG)
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    args = parser.parse_args()

    if not 1 <= args.api_port <= 65535:
        parser.error("--api-port must be between 1 and 65535")
    handler = functools.partial(ReportHandler, directory=str(REPORT_DIR), api_port=args.api_port,
                                gallery_config=args.gallery_config)
    url = f"http://{args.host}:{args.port}/index.html"
    print(f"ClassifyAnything 测试报告前端服务已启动: {url}")
    print("按 Ctrl+C 停止服务。")
    if args.open:
        webbrowser.open(url)
    with ReusableTCPServer((args.host, args.port), handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n服务已停止。")


if __name__ == "__main__":
    main()
