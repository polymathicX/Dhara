"""Parsing and matching of LLM answers. A tiny local server stands in for the model."""

import argparse
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("llm_jobs", Path(__file__).resolve().parents[1] / "scripts" / "105_llm_jobs.py")
jobs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jobs)


def row(act, year, en, bn, number):
    return {"act_id": act, "act_year": year, "act_title_en": en, "act_title_bn": bn, "provision_no_ascii": number, "provision_id": f"{act}_s{number}"}


@pytest.fixture(scope="module")
def matcher():
    return jobs.ActMatcher([
        row("penal", 1860, "The Penal Code, 1860", "1The Penal Code, 1860", "420"), row("penal", 1860, "The Penal Code, 1860", "", "4"),
        row("crpc", 1898, "The Code of Criminal Procedure, 1898", "", "561A"),
        row("dowry", 2018, "যৌতুক নিরোধ আইন, ২০১৮", "যৌতুক নিরোধ আইন, ২০১৮", "3"),
        row("family", 2023, "পারিবারিক আদালত আইন, ২০২৩", "পারিবারিক আদালত আইন, ২০২৩", "5")])


@pytest.mark.parametrize("line, expected", [
    ("Penal Code | দণ্ডবিধি | 1860 | 420", ("penal", "penal_s420")),
    ("The Penal Code, 1860 | দণ্ডবিধি | ১৮৬০ | Section ৪২০", ("penal", "penal_s420")),
    ("Code of Criminal Procedure | ফৌজদারি কার্যবিধি | 1898 | 561-A", ("crpc", "crpc_s561A")),
    ("Dowry Prohibition Act | যৌতুক নিরোধ আইন | 2018 | 3(1)", ("dowry", "dowry_s3")),
    ("Penal Code | দণ্ডবিধি | 1860 | 999", ("penal", None)),
    ("Road Transport Act | সড়ক পরিবহন আইন | 2018 | 3", (None, None)),
])
def test_named_provisions_are_matched_to_the_corpus(matcher, line, expected):
    assert matcher.parse(line) == [expected]


def test_an_older_act_of_the_same_name_is_not_the_newer_one(matcher):
    assert matcher.parse("Family Courts Ordinance | পারিবারিক আদালত অধ্যাদেশ | 1985 | 5")[0][1] is None


def test_lines_that_are_not_answers_are_ignored(matcher):
    assert matcher.parse("Here are the provisions:\n\nPenal Code, section 420") == []


def test_question_lines_drop_numbering_and_english():
    raw = "Here are two questions:\n১. আমার ভাই জমি বিক্রির টাকা নিয়ে আর ফেরত দিচ্ছে না, এখন আমি কী করতে পারি?\n2) \"আমার স্বামী খরচ দেয় না, দুই সন্তান নিয়ে কোথায় যাব?\"\nছোট"
    lines = jobs.question_lines(raw)
    assert len(lines) == 2 and lines[0].startswith("আমার ভাই") and lines[1].endswith("যাব?")


def test_a_stopped_job_continues_without_asking_twice(tmp_path):
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            asked.append(body["messages"][1]["content"])
            reply = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    args = argparse.Namespace(model="m", temperature=0, max_tokens=5, url=f"http://127.0.0.1:{server.server_port}/v1", limit=2, parallel=1)
    path, todo = tmp_path / "out" / "a.jsonl", [(k, "system", k) for k in "abc"]
    jobs.run(args, path, todo)
    args.limit = None
    jobs.run(args, path, todo)
    server.shutdown()
    assert asked == ["a", "b", "c"]
    assert [r["key"] for r in jobs.read_jsonl(path)] == ["a", "b", "c"]
