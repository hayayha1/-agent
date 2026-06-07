"""手动初始化数据库并写入种子数据。

用法：
    python -m scripts.seed_data
"""
from __future__ import annotations

from app.db.base import SessionLocal, init_db
from app.db.seed import seed_all


def main() -> None:
    init_db()
    with SessionLocal() as db:
        seed_all(db)
    print("数据库初始化与种子数据写入完成。")


if __name__ == "__main__":
    main()
