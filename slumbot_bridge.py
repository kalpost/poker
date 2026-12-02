#!/usr/bin/env python3
"""
Zero-dependency Python HTTP bridge connecting your C++ ./slumbot_engine
to the public Slumbot 200 BB Heads-Up No-Limit Hold'em API (https://slumbot.com).

Usage:
  1. Compile the C++ engine:
     g++ -std=c++17 -O3 -Wall -Wextra -pedantic -o slumbot_engine slumbot_engine.cpp arena.cpp equity_engine.cpp bayesian_range.cpp decision_engine.cpp

  2. Run a live benchmark against Slumbot:
     python3 slumbot_bridge.py --hands 200 --verbose
     python3 slumbot_bridge.py --hands 1000 --csv slumbot_results.csv

  3. Offline protocol sanity test (no internet required):
     python3 slumbot_bridge.py --dry-run --hands 20 --verbose
"""

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request

HOST = "https://slumbot.com"
BIG_BLIND = 100


class SlumbotHTTPClient:
    def __init__(self, username=None, password=None, timeout=15):
        self.token = None
        self.timeout = timeout
        if username and password:
            resp = self._post("/api/login", {"username": username, "password": password})
            self.token = resp.get("token")

    def _post(self, path, payload):
        url = HOST + path
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "CppBayesianPokerBot/1.0",
            },
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    if "error_msg" in body:
                        raise RuntimeError(f"Slumbot API error on {path}: {body['error_msg']}")
                    return body
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"Network error calling {url}: {exc}") from exc
                time.sleep(1.0 * (attempt + 1))

    def new_hand(self):
        payload = {"token": self.token} if self.token else {}
        resp = self._post("/api/new_hand", payload)
        if resp.get("token"):
            self.token = resp["token"]
        return resp

    def act(self, incr):
        resp = self._post("/api/act", {"token": self.token, "incr": incr})
        if resp.get("token"):
            self.token = resp["token"]
        return resp


class MockSlumbotClient:
    """Offline mock matching Slumbot's exact JSON format for local --dry-run verification."""

    RANKS = "23456789TJQKA"
    SUITS = "cdhs"

    def __init__(self, seed=42):
        self.rng = random.Random(seed)
        self.hand_num = 0
        self.state = {}

    def new_hand(self):
        self.hand_num += 1
        deck = [r + s for r in self.RANKS for s in self.SUITS]
        self.rng.shuffle(deck)
        client_pos = self.hand_num % 2
        self.state = {
            "client_pos": client_pos,
            "hole_cards": deck[0:2],
            "bot_hole_cards": deck[2:4],
            "full_board": deck[4:9],
            "board": [],
            "action": "",
            "street": 0,
        }
        # If Slumbot is BTN (client_pos == 0), Slumbot acts first preflop
        if client_pos == 0:
            self.state["action"] = "b250"
        return {
            "token": "mock-token",
            "client_pos": client_pos,
            "hole_cards": self.state["hole_cards"],
            "board": [],
            "action": self.state["action"],
        }

    def act(self, incr):
        self.state["action"] += incr
        if incr == "f":
            return {
                "token": "mock-token",
                "client_pos": self.state["client_pos"],
                "hole_cards": self.state["hole_cards"],
                "board": self.state["board"],
                "action": self.state["action"],
                "winnings": -100,
                "baseline_winnings": -100,
            }
        # Simple mock progression to flop -> turn -> river showdown
        if self.state["street"] == 0:
            self.state["action"] += "c/" if incr.startswith("b") else "/"
            self.state["street"] = 1
            self.state["board"] = self.state["full_board"][:3]
            if self.state["client_pos"] == 1:
                self.state["action"] += "b300"
        elif self.state["street"] == 1:
            self.state["action"] += "c/" if incr.startswith("b") else "/"
            self.state["street"] = 2
            self.state["board"] = self.state["full_board"][:4]
            if self.state["client_pos"] == 1:
                self.state["action"] += "k"
        else:
            self.state["board"] = self.state["full_board"][:5]
            winnings = self.rng.choice([-400, 400])
            return {
                "token": "mock-token",
                "client_pos": self.state["client_pos"],
                "hole_cards": self.state["hole_cards"],
                "bot_hole_cards": self.state["bot_hole_cards"],
                "board": self.state["board"],
                "action": self.state["action"] + "c",
                "winnings": winnings,
                "baseline_winnings": winnings,
            }
        return {
            "token": "mock-token",
            "client_pos": self.state["client_pos"],
            "hole_cards": self.state["hole_cards"],
            "board": self.state["board"],
            "action": self.state["action"],
        }


class CppEngineBridge:
    def __init__(self, binary_path):
        self.proc = subprocess.Popen(
            [binary_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )

    def _send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("C++ slumbot_engine exited unexpectedly.")
        return line.strip()

    def new_hand(self, client_pos, hole_cards):
        return self._send(f"NEW_HAND {client_pos} {hole_cards[0]} {hole_cards[1]}")

    def decide(self, client_pos, hole_cards, board, action):
        board_str = "".join(board) if board else "-"
        action_str = action if action else "-"
        resp = self._send(f"DECIDE {client_pos} {hole_cards[0]} {hole_cards[1]} {board_str} {action_str}")
        if " | " in resp:
            incr, thought = resp.split(" | ", 1)
            return incr.strip(), thought.strip()
        return resp.strip(), ""

    def showdown(self, bot_hole_cards, board, was_agg):
        board_str = "".join(board) if board else "-"
        return self._send(f"SHOWDOWN {bot_hole_cards[0]} {bot_hole_cards[1]} {board_str} {1 if was_agg else 0}")

    def stats(self):
        return self._send("STATS")

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
        except Exception:
            pass
        self.proc.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description="Benchmark C++ BayesianEVBot against Slumbot API")
    parser.add_argument("--binary", default="./slumbot_engine", help="Path to compiled C++ slumbot_engine binary")
    parser.add_argument("--hands", type=int, default=100, help="Number of hands to play")
    parser.add_argument("--username", default=None, help="Optional Slumbot username")
    parser.add_argument("--password", default=None, help="Optional Slumbot password")
    parser.add_argument("--verbose", action="store_true", help="Print hand-by-hand actions and bot math")
    parser.add_argument("--csv", default=None, help="Optional CSV file path to log every hand")
    parser.add_argument("--dry-run", action="store_true", help="Test bridge offline with mock Slumbot server")
    args = parser.parse_args()

    client = MockSlumbotClient() if args.dry_run else SlumbotHTTPClient(args.username, args.password)
    engine = CppEngineBridge(args.binary)

    csv_file = open(args.csv, "w", newline="") if args.csv else None
    csv_writer = csv.writer(csv_file) if csv_file else None
    if csv_writer:
        csv_writer.writerow(["hand", "client_pos", "hole_cards", "board", "action", "winnings_chips", "baseline_winnings", "cum_bb"])

    winnings_list = []
    baseline_list = []
    mode_label = "OFFLINE DRY-RUN MOCK" if args.dry_run else "LIVE SLUMBOT.COM (200 BB HUNL)"
    print(f"================================================================================")
    print(f"  BENCHMARKING Hero_BayesBot vs. {mode_label} ({args.hands} hands)")
    print(f"================================================================================")

    try:
        for h in range(1, args.hands + 1):
            r = client.new_hand()
            client_pos = r["client_pos"]
            hole_cards = r["hole_cards"]
            engine.new_hand(client_pos, hole_cards)

            if args.verbose:
                pos_str = "BTN/SB" if client_pos == 1 else "BB"
                print(f"\n--- Hand #{h} [{pos_str}] Hole: {hole_cards} ---")

            while r.get("winnings") is None:
                action = r.get("action", "")
                board = r.get("board", [])
                incr, thought = engine.decide(client_pos, hole_cards, board, action)
                if args.verbose:
                    print(f"  Board={board} Action='{action}' -> Sending '{incr}'  {thought}")
                r = client.act(incr)

            w = float(r["winnings"])
            bw = float(r.get("baseline_winnings", w))
            winnings_list.append(w)
            baseline_list.append(bw)

            if r.get("bot_hole_cards") and len(r.get("board", [])) >= 3:
                was_agg = "b" in r.get("action", "").split("/", 1)[-1]
                engine.showdown(r["bot_hole_cards"], r["board"], was_agg)

            if args.verbose:
                opp_cards = r.get("bot_hole_cards", "hidden")
                print(f"  Result: {w:+.0f} chips ({w / BIG_BLIND:+.2f} BB) | Final Action='{r.get('action')}' | Slumbot={opp_cards}")
            elif h % 25 == 0 or h == args.hands:
                mean_bb100 = (sum(winnings_list) / BIG_BLIND) / (h / 100.0)
                print(f"  Progress: {h}/{args.hands} hands | Cumulative: {sum(winnings_list)/BIG_BLIND:+.1f} BB | Rate: {mean_bb100:+.1f} BB/100")

            if csv_writer:
                csv_writer.writerow([
                    h, client_pos, "".join(hole_cards), "".join(r.get("board", [])),
                    r.get("action", ""), w, bw, round(sum(winnings_list) / BIG_BLIND, 2)
                ])
    finally:
        learned = engine.stats()
        engine.close()
        if csv_file:
            csv_file.close()

    n = len(winnings_list)
    if n > 0:
        total_bb = sum(winnings_list) / BIG_BLIND
        mean_bb = total_bb / n
        var_bb = sum(((w / BIG_BLIND) - mean_bb) ** 2 for w in winnings_list) / n
        se_bb100 = (math.sqrt(var_bb) / math.sqrt(n)) * 100.0
        ci95 = 1.96 * se_bb100
        bb100 = mean_bb * 100.0

        base_bb100 = (sum(baseline_list) / BIG_BLIND) / (n / 100.0)

        print(f"\n================================================================================")
        print(f"  FINAL BENCHMARK SUMMARY ({n} hands vs. {mode_label})")
        print(f"================================================================================")
        print(f"  Total Profit       : {total_bb:+.2f} BB ({sum(winnings_list):+.0f} chips)")
        print(f"  Winrate (Raw)      : {bb100:+.2f} +/- {ci95:.2f} BB/100 (95% CI)")
        print(f"  Winrate (Baseline) : {base_bb100:+.2f} BB/100 (Slumbot variance-reduced)")
        print(f"  Learned Opp Model  : {learned}")
        print(f"================================================================================")


if __name__ == "__main__":
    main()