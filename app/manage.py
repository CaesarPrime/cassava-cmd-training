"""Command-line tasks.  Usage:
    python manage.py init-db
    python manage.py create-admin <username> "<Full Name>"
"""
import getpass
import sys

import db as dbm
from app import BASE, hash_password  # noqa: F401
import os
import sqlite3


def main():
    path = os.environ.get("DATABASE", os.path.join(BASE, "instance", "cassava_cmd.sqlite3"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dbm.init_db(path)
    if len(sys.argv) >= 2 and sys.argv[1] == "init-db":
        print("Database ready at", path)
    elif len(sys.argv) >= 4 and sys.argv[1] == "create-admin":
        pw = getpass.getpass("Password (at least 8 characters): ")
        if len(pw) < 8:
            sys.exit("Password too short.")
        con = sqlite3.connect(path)
        con.execute("INSERT INTO users (full_name, username, password_hash, role) VALUES (?, ?, ?, 'admin')",
                    (sys.argv[3], sys.argv[2].lower(), hash_password(pw)))
        con.commit()
        print("Administrator created:", sys.argv[2])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
