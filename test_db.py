from sqlalchemy import create_engine, text

eng = create_engine("postgresql+psycopg2://alhadad@localhost:5432/scan_dw")

with eng.connect() as c:
    print(c.execute(text("select version()")).scalar())
