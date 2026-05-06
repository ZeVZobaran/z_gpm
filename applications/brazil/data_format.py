# -*- coding: utf-8 -*-
"""
Created on Mon May  4 14:11:32 2026

ad-hoc data creator for Brazil implementation of the zQPM

@author: c337191
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.seasonal import STL
import matplotlib.pyplot as plt

path = r'D:\Users\c337191\Documents\z_gpm'
data_path = f'{path}/data'

# we want to end up with:
# gdp cpi cpi target interest rate fx 
# cmdt, global gap, risk rate

# %% gdp and global gap

gdp_raw = pd.read_csv(
    f'{data_path}/IMF_GDP.csv'
    )

bz_gdp = gdp_raw.iloc[14, 10:].dropna()

ln_bz_gdp = bz_gdp.apply(lambda x: np.log(x))
ln_bz_gdp.index = pd.to_datetime(ln_bz_gdp.index)

# using non-trade wegihted. Didn't find a good China series as of yet...
ex_bz_gdp = gdp_raw.iloc[:, 10:].sum() - gdp_raw.iloc[14, 10:]
ln_global = ex_bz_gdp.apply(lambda x: np.log(x)).dropna()
cycle, trend = hpfilter(ln_global, lamb=1600)

global_gap = 100*cycle
global_gap.index = pd.to_datetime(global_gap.index)

data_dict = {
    'y': ln_bz_gdp,
    'xstar': global_gap
    }

# %% cpi_gap, cpi target

cpi_raw = pd.read_csv(
    f'{data_path}/IMF_CPI.csv'
    )
bz_cpi = 400*cpi_raw.iloc[118, 9:].apply(lambda x: np.log(x)).diff()
bz_cpi = bz_cpi.iloc[4:]
stl = STL(bz_cpi, period=4)
res = stl.fit()
bz_cpi_sa = bz_cpi - res.seasonal


cpi_tgt = pd.read_excel(
    f'{data_path}/BCB_Meta.xlsx'
    )
cpi_tgt = cpi_tgt.rename(columns={"date": "year", "meta": "target"})
cpi_tgt["year"] = cpi_tgt["year"].astype(int)
cpi_tgt["date"] = pd.to_datetime(cpi_tgt["year"], format="%Y")
cpi_tgt = cpi_tgt.set_index("date")[["target"]]
cpi_tgt_q = cpi_tgt.resample("QS").ffill()


bz_cpi_sa.index = pd.to_datetime(bz_cpi_sa.index)
bz_cpi_sa = bz_cpi_sa.sort_index()

cpi_df = pd.concat([bz_cpi_sa, cpi_tgt_q], axis=1)
cpi_df.columns = ["inflation", "target"]
cpi_df["pi_gap"] = cpi_df["inflation"] - cpi_df["target"]

data_dict['pi'] = cpi_df["pi_gap"]
data_dict['pi_target'] = cpi_df["target"]

# %% policy rates

selic = pd.read_csv(
    f'{data_path}/BCB_Selic.csv', sep=';'
    )
ffunds = pd.read_csv(
    f'{data_path}/FRED_Fed_Funds.csv'
    )
ffunds['observation_date'] = pd.to_datetime(ffunds['observation_date'])
ffunds = ffunds.set_index('observation_date')
ffunds_q = ffunds.resample('QS').mean()

selic = selic.rename(columns={
    "Data": "date",
    "432 - Taxa de juros - Meta Selic definida pelo Copom - % a.a.": "selic"
})
selic = selic.iloc[:-1]
# Parse dates
selic["date"] = pd.to_datetime(selic["date"], dayfirst=True)
# Convert to numeric (comma → dot)
selic["selic"] = (
    selic ["selic"]
    .astype(str)
    .str.replace(",", ".", regex=False)
    .astype(float)
)

# Set index
selic = selic.set_index("date").sort_index()
selic_q = selic["selic"].resample("QS").mean()


data_dict['i'] = selic_q
data_dict['i_star'] = ffunds_q.iloc[:, 0]

# %% FX, commodities and CDS

cds = pd.read_excel(
    f'{data_path}/BBG_cds_rate_tickers.xlsx', sheet_name='example', header=[0]
    )
cds = cds.rename(columns={'Unnamed: 0': 'date'})
cds["date"] = pd.to_datetime(cds["date"])
cds = cds.set_index("date").sort_index()
cds_q = cds["bz_risk"].resample("QS").mean()

fx_raw = pd.read_csv(
    f'{data_path}/BCB_FX.csv', sep=';'
    ).iloc[:-1]

brl = fx_raw.rename(columns={
    'Date': 'date',
    '3698 - Exchange rate - Free - United States dollar (sale) - period average - 3698 - c.m.u./US$': 'brl'
    })
brl["date"] = pd.to_datetime(brl["date"])
brl = brl.set_index("date").sort_index()
brl["brl"] = pd.to_numeric(brl["brl"], errors="coerce")
brl = brl.resample('QS').mean()

ln_brl = brl.apply(lambda x: np.log(x))


cmdt = pd.read_csv(
    f'{data_path}/FRED_cmdt.csv'
    )
cmdt = cmdt.rename(columns={'PALLFNFINDEXQ': 'index'})
cmdt['observation_date'] = pd.to_datetime(cmdt['observation_date'])
cmdt = cmdt.set_index('observation_date')
cmdt_q = 400*cmdt.resample('QS').mean().apply(lambda x: np.log(x)).diff().dropna()

cmdt_df = pd.concat([cmdt_q, cpi_tgt_q], axis=1)
cmdt_df.columns = ["cmdt", "target"]
cmdt_df["cmdt_gap"] = cmdt_df["cmdt"] - cmdt_df["target"]


data_dict['s'] = ln_brl.iloc[:, 0]
data_dict['risk'] = cds_q
data_dict['risk'] = cds_q
data_dict['commodity'] = cmdt_df["cmdt_gap"]

# %% Fiscal

fiscal_raw = pd.read_csv(
    f'{data_path}/BCB_Deficit.csv', sep=';'
    ).dropna()[:-1]

fiscal = fiscal_raw.rename(columns={
    'Date': 'date',
    '5364 - PBSR (%GDP) - Current monthly flows - Primary result - Total - Consolidated public sector - %': 'deficit'
    })
month_map = {
    "jan": "01", "fev": "02", "mar": "03", "abr": "04",
    "mai": "05", "jun": "06", "jul": "07", "ago": "08",
    "set": "09", "out": "10", "nov": "11", "dez": "12"
}

# Convert "dez/01" → "2001-12"
fiscal["date"] = fiscal["date"].str.lower()
fiscal["date"] = fiscal["date"].str.replace(
    r"([a-z]{3})/(\d{2})",
    lambda x: f"20{x.group(2)}-{month_map[x.group(1)]}",
    regex=True
)

fiscal["date"] = pd.to_datetime(fiscal["date"])
fiscal = fiscal.set_index("date").sort_index()
fiscal["deficit"] = pd.to_numeric(fiscal["deficit"], errors="coerce")
fiscal_q = fiscal["deficit"].resample("QS").mean()

data_dict['fiscal'] = fiscal_q

# %% Final df

data_df = pd.DataFrame(data_dict).dropna()
data_df = data_df.sort_index()
data_df.to_csv(f'{data_path}/format/brazil_f.csv')
























