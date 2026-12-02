"""A loopback stand-in for the model servers of both modes; it records every request it gets."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Only catches a hang; every wait it limits ends by an event.
HANG_S = 60


def completion(content):
    """The JSON body of a chat completion whose one message holds `content`."""
    message = {"role": "assistant", "content": content}
    return json.dumps(
        {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        }
    ).encode()


def models(*ids):
    """The JSON body of a model list."""
    data = [{"id": name, "object": "model", "created": 0, "owned_by": "x"} for name in ids]
    return json.dumps({"object": "list", "data": data}).encode()


class ModelServer:
    """Answers every request with `status`, `headers` and `body`. With `hold` the body is spaces that keep
    coming, without an end, until the client hangs up (`hung_up`) or the test ends (`release`)."""

    def __init__(self):
        self.status, self.headers, self.body = 200, {}, completion("ok")
        self.hold = False
        self.hung_up, self.release = threading.Event(), threading.Event()
        self.requests = []
        self.url = ""

    def record(self, handler):
        raw = handler.rfile.read(int(handler.headers.get("content-length") or 0))
        body = json.loads(raw) if raw else None
        self.requests.append({"path": handler.path, "headers": handler.headers, "body": body})

    def answer(self, handler):
        handler.send_response(self.status)
        for name, value in {"content-type": "application/json", **self.headers}.items():
            handler.send_header(name, value)
        if self.hold:
            handler.send_header("content-length", str(len(self.body) + 10**6))
            handler.end_headers()
            for _ in range(HANG_S * 20):
                handler.wfile.write(b" ")
                if self.release.wait(0.05):
                    return
        handler.send_header("content-length", str(len(self.body)))
        handler.end_headers()
        handler.wfile.write(self.body)


@contextmanager
def model_server():
    fake = ModelServer()

    class Handler(BaseHTTPRequestHandler):
        def handle_one(self):
            fake.record(self)
            try:
                fake.answer(self)
            except OSError:  # the client hung up
                self.close_connection = True
                fake.hung_up.set()

        do_GET = do_POST = do_CONNECT = handle_one

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    fake.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield fake
    finally:
        fake.release.set()
        server.shutdown()
        server.server_close()
        thread.join(HANG_S)
