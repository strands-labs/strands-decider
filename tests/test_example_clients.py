"""The example clients against a server that answers with an error, or that is not there."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from examples.extract_text_with_choices.extract import HttpDecider
from examples.strands._client import Decider, ServerError, ServerUnavailable

DETAIL = "question 'q': prompt of 9000 tokens exceeds the limit of 8192 tokens"


class _Refuses(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        body = json.dumps({"detail": DETAIL}).encode()
        self.send_response(422)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    """An HTTP server that refuses every request, as `serve` refuses a state over its window."""
    httpd = HTTPServer(("127.0.0.1", 0), _Refuses)
    thread = threading.Thread(target=httpd.serve_forever)
    thread.start()
    yield httpd
    httpd.shutdown()
    thread.join()
    httpd.server_close()


CLIENTS = [(HttpDecider, SystemExit, SystemExit), (Decider, ServerError, ServerUnavailable)]


@pytest.mark.parametrize(("client", "refused", "_"), CLIENTS)
def test_a_refusal_shows_the_servers_reason(server, client, refused, _):
    with pytest.raises(refused) as e:
        client(f"http://127.0.0.1:{server.server_port}").ask("a long document", {})
    assert "422" in str(e.value) and DETAIL in str(e.value)
    assert "Start one with" not in str(e.value)


@pytest.mark.parametrize(("client", "_", "unavailable"), CLIENTS)
def test_no_server_says_how_to_start_one(client, _, unavailable):
    with socket.socket() as probe:  # a port that nothing listens on once this closes
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(unavailable, match="Start one with"):
        client(f"http://127.0.0.1:{port}").ask("a document", {})
