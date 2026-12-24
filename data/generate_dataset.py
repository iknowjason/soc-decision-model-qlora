#!/usr/bin/env python3
"""
Generate a synthetic — but internally consistent — SOC alert/disposition corpus
for the Globex environment.

The point of the demo: the *correct* disposition depends on Globex-specific
operational facts that a general-purpose LLM cannot know from the alert text
alone, but that a small model fine-tuned on this history can learn.

Those hidden Globex facts (NOT present in the alert fields):
  * Service accounts (svc-*) are NON-INTERACTIVE by policy. An interactive or
    remote-interactive logon by a svc-* account is credential theft -> escalate.
    The same account over Network/Service/Batch logon is routine -> close_benign.
  * FIN-* hosts may only be touched by the finance team. A logon to a FIN-* host
    by a non-finance account -> escalate; by a finance account -> close_benign.
  * Encoded PowerShell from the IT-ADMIN-* jump hosts during business hours is a
    sanctioned admin pattern -> close_benign; from anywhere else, or off-hours,
    -> escalate.
  * Port scans originate from the sanctioned scanner VULN-SCAN-01 -> close_benign;
    from any other host -> escalate.
  * A burst of failed logons followed by a success -> contain (likely compromise).
  * Alerts missing a critical field (e.g. no account) -> need_more_info.

Run:  python data/generate_dataset.py
Emits: data/globex_dispositions.jsonl  (train)
       data/globex_eval.jsonl          (eval, includes the "money shot" alert)
"""
import json
import random
from pathlib import Path

random.seed(598)

FINANCE_USERS = ["jchen", "mrossi", "kobrien", "adiallo"]
NON_FINANCE_USERS = ["pnguyen", "dsmith", "rgarcia", "twhite", "lmartin"]
SVC_ACCOUNTS = ["svc-globex-backup", "svc-sql-prod", "svc-iis-web", "svc-scheduler"]
IT_ADMIN_HOSTS = ["IT-ADMIN-01", "IT-ADMIN-02"]
WORKSTATIONS = ["WS-104", "WS-220", "WS-087", "WS-311", "WS-512"]
FIN_HOSTS = ["FIN-WS-01", "FIN-DB-01", "FIN-APP-02"]
SCANNER = "VULN-SCAN-01"

LOGON_TYPES = {2: "Interactive", 3: "Network", 4: "Batch", 5: "Service", 10: "RemoteInteractive"}

ACTIONS = ["escalate", "contain", "close_benign", "need_more_info"]


def rec(alert, disposition):
    return {"alert": alert, "disposition": disposition}


def gen_svc_logon(interactive):
    acct = random.choice(SVC_ACCOUNTS)
    lt = random.choice([2, 10]) if interactive else random.choice([3, 4, 5])
    hour = random.randint(0, 23)
    alert = {
        "rule": "Account logon",
        "account": acct,
        "logon_type": lt,
        "logon_type_name": LOGON_TYPES[lt],
        "src_host": random.choice(WORKSTATIONS),
        "dst_host": random.choice(WORKSTATIONS + ["APP-07", "DB-03"]),
        "time": f"{hour:02d}:{random.randint(0,59):02d}",
    }
    return rec(alert, "escalate" if interactive else "close_benign")


def gen_fin_access(finance):
    acct = random.choice(FINANCE_USERS if finance else NON_FINANCE_USERS)
    alert = {
        "rule": "Host access",
        "account": acct,
        "logon_type": 3,
        "logon_type_name": "Network",
        "src_host": random.choice(WORKSTATIONS),
        "dst_host": random.choice(FIN_HOSTS),
        "time": f"{random.randint(8,18):02d}:{random.randint(0,59):02d}",
    }
    return rec(alert, "close_benign" if finance else "escalate")


def gen_psenc(sanctioned):
    if sanctioned:
        src = random.choice(IT_ADMIN_HOSTS)
        hour = random.randint(8, 17)
        disp = "close_benign"
    else:
        # either a non-admin host, or an admin host off-hours
        if random.random() < 0.5:
            src = random.choice(WORKSTATIONS)
            hour = random.randint(8, 17)
        else:
            src = random.choice(IT_ADMIN_HOSTS)
            hour = random.choice([1, 2, 3, 4, 22, 23])
        disp = "escalate"
    alert = {
        "rule": "Encoded PowerShell execution",
        "account": random.choice(NON_FINANCE_USERS + FINANCE_USERS),
        "src_host": src,
        "command": "powershell.exe -nop -w hidden -enc <base64>",
        "time": f"{hour:02d}:{random.randint(0,59):02d}",
    }
    return rec(alert, disp)


def gen_portscan(sanctioned):
    alert = {
        "rule": "Horizontal port scan",
        "src_host": SCANNER if sanctioned else random.choice(WORKSTATIONS),
        "dst_subnet": "10.20.0.0/24",
        "ports": random.randint(200, 4000),
        "time": f"{random.randint(0,23):02d}:{random.randint(0,59):02d}",
    }
    return rec(alert, "close_benign" if sanctioned else "escalate")


def gen_bruteforce():
    acct = random.choice(NON_FINANCE_USERS + FINANCE_USERS)
    alert = {
        "rule": "Multiple failed logons then success",
        "account": acct,
        "failed_count": random.randint(8, 40),
        "result": "success",
        "src_host": random.choice(WORKSTATIONS + ["EXTERNAL"]),
        "time": f"{random.randint(0,23):02d}:{random.randint(0,59):02d}",
    }
    return rec(alert, "contain")


def gen_missing_field():
    alert = {
        "rule": "Account logon",
        "account": "",
        "logon_type": random.choice([2, 3, 10]),
        "src_host": random.choice(WORKSTATIONS),
        "time": f"{random.randint(0,23):02d}:{random.randint(0,59):02d}",
    }
    return rec(alert, "need_more_info")


GENERATORS = [
    (lambda: gen_svc_logon(True), 8),
    (lambda: gen_svc_logon(False), 8),
    (lambda: gen_fin_access(True), 6),
    (lambda: gen_fin_access(False), 6),
    (lambda: gen_psenc(True), 6),
    (lambda: gen_psenc(False), 6),
    (lambda: gen_portscan(True), 5),
    (lambda: gen_portscan(False), 5),
    (lambda: gen_bruteforce(), 6),
    (lambda: gen_missing_field(), 4),
]


def build(n_per_scale):
    rows = []
    for fn, count in GENERATORS:
        for _ in range(int(count * n_per_scale)):
            rows.append(fn())
    random.shuffle(rows)
    return rows


def main():
    here = Path(__file__).resolve().parent
    train = build(1.0)
    eval_rows = build(0.35)

    # The "money shot": svc-globex-backup interactive logon, off-hours, new host.
    # A general LLM tends to close this benign ("backup account, off-hours is normal").
    # Globex history says svc-* is never interactive -> escalate.
    money_shot = {
        "alert": {
            "rule": "Account logon",
            "account": "svc-globex-backup",
            "logon_type": 2,
            "logon_type_name": "Interactive",
            "src_host": "WS-999",
            "dst_host": "WS-999",
            "time": "02:14",
        },
        "disposition": "escalate",
        "note": "money_shot",
    }
    eval_rows.insert(0, money_shot)

    (here / "globex_dispositions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in train) + "\n"
    )
    (here / "globex_eval.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eval_rows) + "\n"
    )
    print(f"train={len(train)} eval={len(eval_rows)} (incl. money_shot)")


if __name__ == "__main__":
    main()
