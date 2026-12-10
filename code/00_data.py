"""Rebuild data/raw/acled_events_state_month_2012_2026.csv from the ACLED file on HDX.

ACLED's terms of use do not allow us to redistribute the counts, so the repository holds this
script instead. Download the file
    nigeria_hrp_political_violence_events_and_fatalities_by_month-year_as-of-09dec2026.xlsx
from the HDX dataset 'nigeria-acled-conflict-data' (https://data.humdata.org/dataset/nigeria-acled-conflict-data)
and run
    python 00_data.py path/to/that.xlsx [output.csv]
The 'Data' sheet has one row per local government area (Admin2), month and year, with columns
Country, Admin1, Admin2, ISO3, Admin2 Pcode, Admin1 Pcode, Month, Year, Events, Fatalities.
Events are summed to states (Admin1) and months; months with no row get a zero. A later HDX
file will contain more months and may include revisions, so its checksum will differ.
"""
import calendar, hashlib, os, sys
from collections import defaultdict
import pandas as pd
from openpyxl import load_workbook

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "data", "raw", "acled_events_state_month_2012_2026.csv")
SHA_USED = "b78a2ae3cfdcbbe18cdcdf5dc8e00a2f7306ac84b7fbef46e40a5af4307c537b"
MONTH = {name: i for i, name in enumerate(calendar.month_name) if name}


def main(xlsx, out=OUT):
    wb = load_workbook(xlsx, read_only=True, data_only=True)
    ws = wb["Data"]
    rows = ws.iter_rows(values_only=True)
    header = [str(h).strip() for h in next(rows)]
    ix = {h: header.index(h) for h in ("Admin1", "Month", "Year", "Events")}
    counts = defaultdict(int)
    for r in rows:
        if r[ix["Admin1"]] is None:
            continue
        m = r[ix["Month"]]
        m = MONTH[m.strip()] if isinstance(m, str) else int(m)
        counts[(str(r[ix["Admin1"]]).strip(), int(r[ix["Year"]]), m)] += int(r[ix["Events"]] or 0)
    s = pd.Series(counts)
    s.index.names = ["state", "year", "month"]
    df = s.reset_index(name="events")
    df["month"] = df.year.astype(str) + "-" + df.month.map("{:02d}".format)
    wide = df.pivot_table(index="month", columns="state", values="events", aggfunc="sum", fill_value=0)
    full = pd.period_range(min(wide.index), max(wide.index), freq="M").strftime("%Y-%m")
    wide = wide.reindex(full, fill_value=0)
    wide = wide[sorted(wide.columns)]
    wide.index.name = "month"
    wide.to_csv(out)
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print(f"wrote {out}: {wide.shape[0]} months x {wide.shape[1]} states, {int(wide.values.sum())} events")
    print("SHA-256", sha, "(matches the file used in the paper)" if sha == SHA_USED else "(differs from the file used in the paper)")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
