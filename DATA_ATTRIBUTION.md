# Data Attribution and Use

The 50,000-product catalog and 200-session public evaluation split used by **ShelfScout** are downloaded at setup time from the public **TikTok TechJam 2026 Conversational E-Commerce Search Challenge** kit (`TechJam2026/techjam-conversational-search`), derived from **Amazon Reviews 2023** (McAuley Lab, UCSD):

- Source dataset: https://amazon-reviews-2023.github.io/ (`Clothing_Shoes_and_Jewelry`)
- Public challenge kit & local evaluator: https://github.com/TechJam2026/techjam-conversational-search

Raw catalog archives, SQLite databases, and generated vector caches are excluded from version control (`.gitignore`) and fetched locally via `scripts/download_catalog.py` with SHA256 verification.
