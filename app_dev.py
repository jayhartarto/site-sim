import os
import sys
import uuid
import io

import pandas as pd
import geopandas as gpd
import numpy as np

from flask import (
    Flask,
    request,
    jsonify,
    Response,
    render_template,
    send_file,
    redirect,
    url_for
)
from shapely.geometry import Point, box
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ── App & In‐Memory Job Store ────────────────────────────────────────────────
app = Flask(__name__)
jobs = {}


# ── Configuration & Data Loading ─────────────────────────────────────────────
if getattr(sys, 'frozen', False):
    BASE = sys._MEIPASS
else:
    BASE = os.path.abspath('.')

GRID_CSV   = os.path.join(BASE, 'grid_150_adj.csv')
SITE_CSV   = os.path.join(BASE, 'combined_site.csv')
MERGED_SHP = os.path.join(BASE, 'merged_grid_polygons.shp')

app = Flask(__name__)

# Load grid (population) & build spatial index
grid_df = pd.read_csv(GRID_CSV)
grid_df.columns = grid_df.columns.str.strip()
grid_gdf = gpd.GeoDataFrame(
    grid_df,
    geometry=gpd.points_from_xy(grid_df.longitude, grid_df.latitude),
    crs='EPSG:4326'
).to_crs(epsg=3857)
grid_sindex = grid_gdf.sindex

# Load site inventory
site_df = pd.read_csv(SITE_CSV)
site_df.columns = site_df.columns.str.strip()
site_gdf = gpd.GeoDataFrame(
    site_df,
    geometry=gpd.points_from_xy(site_df.LONGITUDE, site_df.LATITUDE),
    crs='EPSG:4326'
).to_crs(epsg=3857)

# Precompute ARPU percentiles (5th,95th), stripping commas first
arpu_series = site_gdf['arpu'].astype(str).str.replace(',', '', regex=False)
arpu_vals   = pd.to_numeric(arpu_series, errors='coerce').dropna().values

if len(arpu_vals):
    p5, p95 = np.percentile(arpu_vals, [5, 95])
    # if either percentile is NaN, use a default range
    if np.isnan(p5) or np.isnan(p95):
        ARPU_P05, ARPU_P95 = 20000.0, 80000.0
    else:
        ARPU_P05, ARPU_P95 = float(p5), float(p95)
else:
    # no valid data → default range
    ARPU_P05, ARPU_P95 = 20000.0, 80000.0


# Load and reproject merged grid polygons for map display
merged_grid_gdf = gpd.read_file(MERGED_SHP).to_crs(epsg=3857)

# ── Core Routines ────────────────────────────────────────────────────────────
def simulate_site_coverage(lat, lon):
    pt = Point(lon, lat)
    pt3857 = gpd.GeoSeries([pt], crs='EPSG:4326').to_crs(epsg=3857).iloc[0]
    buf = pt3857.buffer(2000)
    idxs = list(grid_sindex.intersection(buf.bounds))
    sel = grid_gdf.iloc[idxs]
    within = sel[sel.within(buf)]
    if within.empty:
        return {"telkomselPopulation":"0","xlPopulation":"0","iohPopulation":"0",
                "smartfrenPopulation":"0","noCoveragePopulation":"0","totalPopulation":"0"}
    tel = xl = ioh = smart = 0
    for _, cell in within.iterrows():
        cpt = cell.geometry
        df = site_gdf[(site_gdf.distance(cpt)<=2000)&(site_gdf['reference']=='YES')]
        if not df[df['Operator']=='Telkomsel'].empty:
            tel += cell['pop_3']
        elif not df[df['Operator']=='XL'].empty:
            xl  += cell['pop_3']
        elif not df[df['Operator']=='IOH'].empty:
            ioh += cell['pop_3']
        elif not df[df['Operator']=='Smartfren'].empty:
            smart += cell['pop_3']
    total = within['pop_3'].sum()
    no_cov = total - (tel+xl+ioh+smart)
    fmt = lambda v: f"{int(v):,}"
    return {
        "telkomselPopulation": fmt(tel),
        "xlPopulation": fmt(xl),
        "iohPopulation": fmt(ioh),
        "smartfrenPopulation": fmt(smart),
        "noCoveragePopulation": fmt(no_cov),
        "totalPopulation": fmt(total)
    }

def get_nearest_site(lat, lon, operator, infra_filter=None):
    pt = Point(lon, lat)
    pt3857 = gpd.GeoSeries([pt], crs='EPSG:4326').to_crs(epsg=3857).iloc[0]
    df = site_gdf[
        (site_gdf['Operator'] == operator) &
        (site_gdf['reference'] == 'YES')
    ]
    if infra_filter:
        # ensure we have a list of strings
        if isinstance(infra_filter, str):
            infra_filter = [infra_filter]
        infra_strs = [str(x) for x in infra_filter]
        # compare new_infra as strings
        df = df[df['new_infra'].astype(str).isin(infra_strs)]
    if df.empty:
        return None, None, None

    df = df.copy()
    df['dist_m'] = df.geometry.distance(pt3857)
    df = df.dropna(subset=['dist_m'])
    if df.empty:
        return None, None, None

    rec = df.loc[df['dist_m'].idxmin()]
    return rec, rec['dist_m'] / 1000.0, rec.get('fb_share', 0)


def get_two_nearest_sites(lat, lon, operator, infra_filter=None):
    pt = Point(lon, lat)
    pt3857 = gpd.GeoSeries([pt], crs='EPSG:4326').to_crs(epsg=3857).iloc[0]
    df = site_gdf[
        (site_gdf['Operator'] == operator) &
        (site_gdf['reference'] == 'YES')
    ]
    if infra_filter:
        if isinstance(infra_filter, str):
            infra_filter = [infra_filter]
        infra_strs = [str(x) for x in infra_filter]
        df = df[df['new_infra'].astype(str).isin(infra_strs)]
    if df.empty:
        return None, None

    df = df.copy()
    df['dist_m'] = df.geometry.distance(pt3857)
    df = df.dropna(subset=['dist_m'])
    if df.empty:
        return None, None

    top2 = df.nsmallest(2, 'dist_m')
    if len(top2) == 1:
        return top2.iloc[0], None
    return top2.iloc[0], top2.iloc[1]

def predict(lat, lon, infra_filter=[]):
    cov   = simulate_site_coverage(lat, lon)
    tel   = float(cov['telkomselPopulation'].replace(',',''))
    nocov = float(cov['noCoveragePopulation'].replace(',',''))
    comp  = sum(float(cov[k].replace(',',''))
                for k in ['xlPopulation','iohPopulation','smartfrenPopulation'])

    exist, _, fb_share = get_nearest_site(lat, lon, 'Telkomsel', ['existing'])
    fb = float(fb_share)

    # dynamic uptake
    extra = 0.35 if fb<30 else 0.3 if fb<40 else 0.25 if fb<60 else 0.15
    uptake = min(fb/100+extra,1.0)
    nocov_subs = nocov * uptake
    tel_subs   = tel * 0.50
    # e.g. stronger Facebook share = harder to win away competitor users
    comp_factor = 0.20 if fb<30 else 0.30 if fb<50 else 0.40
    comp_subs   = comp * comp_factor

    raw_subs = nocov_subs + tel_subs + comp_subs

    # cap by avg PGB
    near1, near2 = get_two_nearest_sites(lat, lon, 'Telkomsel', ['existing'])
    pgbs = []
    for s in (near1, near2):
        if s is not None and 'pgb' in s:
            val = s['pgb']
        elif s is not None and 'PGB' in s:
            val = s['PGB']
        else:
            continue
        try:
            num = float(str(val).replace(',',''))
            pgbs.append(num)
        except:
            pass
    cap = np.mean(pgbs) if pgbs else raw_subs
    if raw_subs > cap:
        final_subs = cap + (raw_subs - cap)*0.2   # allow overshoot at 50% of the excess
    else:
        final_subs = raw_subs


    # fetch both existing and new‐infra site ARPUs
    # fetch both existing and new‐infra site ARPUs
    exist_rec, _, _ = get_nearest_site(lat, lon, 'Telkomsel', ['existing'])
    if exist_rec is not None:
        exist_arpu = float(str(exist_rec['arpu']).replace(',', ''))
    else:
        exist_arpu = 0.0

    new_rec, new_dist, _ = get_nearest_site(lat, lon, 'Telkomsel', infra_filter)
    if new_rec is not None:
        new_arpu = float(str(new_rec['arpu']).replace(',', ''))
    else:
        new_arpu = 0.0


    # blend: 70% new‐infra + 30% existing
    blended_arpu = 0.4 * new_arpu + 0.55 * exist_arpu

    # winsorize only if percentiles are valid
    if (ARPU_P05 is not None and ARPU_P95 is not None
        and not np.isnan(ARPU_P05) and not np.isnan(ARPU_P95)):
        arpu = float(np.clip(blended_arpu, ARPU_P05, ARPU_P95))
    else:
        arpu = blended_arpu

    # distance discount + revenue
    factor  = 0.90 if (new_dist is not None and new_dist > 7) else 0.95
    revenue = final_subs * arpu * factor

    return {
        'telkomselPopulation':    int(tel),
        'competitorPopulation':   int(comp),
        'noCoveragePopulation':   int(nocov),
        'fbShare':                float(fb),
        'nocovUptakeFraction':    float(uptake),
        'predictedSubscribers':   int(final_subs),
        'avgPGB':                 int(cap),
        'newInfraARPU':           float(arpu),
        'newInfraDistance_km':    float(new_dist) if new_dist is not None else None,
        'distanceFactor':         float(factor),
        'predictedRevenue':       float(revenue)
    }



# ── Flask Routes ─────────────────────────────────────────────────────────────
@app.route('/')

def index():
    return render_template('index.html')

@app.route('/get_grid_by_bbox')
def get_grid():
    bbox = request.args.get('bbox')
    if not bbox: return jsonify(error="bbox?"),400
    minx,miny,maxx,maxy = map(float,bbox.split(','))
    poly3857 = gpd.GeoSeries([box(minx,miny,maxx,maxy)],
                             crs='EPSG:4326').to_crs(epsg=3857).iloc[0]
    cand = merged_grid_gdf[merged_grid_gdf.intersects(poly3857)]
    geo = cand.to_crs(epsg=4326).__geo_interface__ if not cand.empty else {"type":"FeatureCollection","features":[]}
    return jsonify(geo)

@app.route('/get_sites_by_bbox')
def get_sites():
    bbox = request.args.get('bbox'); op=request.args.get('operator')
    if not bbox or not op: return jsonify(error="..."),400
    minx,miny,maxx,maxy = map(float,bbox.split(','))
    poly3857 = gpd.GeoSeries([box(minx,miny,maxx,maxy)],
                             crs='EPSG:4326').to_crs(epsg=3857).iloc[0]
    filt = site_gdf[(site_gdf['Operator']==op)&site_gdf.within(poly3857)]
    geo = filt.to_crs(epsg=4326).__geo_interface__ if not filt.empty else {"type":"FeatureCollection","features":[]}
    return jsonify(geo)

@app.route('/simulate', methods=['POST'])
def simulate():
    data = request.get_json() or {}
    lat, lon = data.get('lat'), data.get('lon')
    infra    = data.get('new_infra', [])

    if lat is None or lon is None:
        return jsonify(error="lat & lon required"), 400

    # 1) Get the coverage prediction
    result = predict(lat, lon, infra)

    # 2) Nearest existing site
    exist_rec, exist_dist, exist_fb = get_nearest_site(lat, lon, 'Telkomsel', ['existing'])
    if exist_rec is not None:
        result.update({
            "existingSiteId":      exist_rec.get('site_id'),
            "existingDistance_km": exist_dist,
            "existingPGB":         exist_rec.get('pgb'),
            "existingARPU":        exist_rec.get('arpu'),
            "existingRevenue":     exist_rec.get('revenue'),
            "existingFbShare":     exist_fb
        })
    else:
        result.update({
            "existingSiteId":      None,
            "existingDistance_km": None,
            "existingPGB":         None,
            "existingARPU":        None,
            "existingRevenue":     None,
            "existingFbShare":     None
        })

    # 3) Find second‐nearest existing for fallback
    first, second = get_two_nearest_sites(lat, lon, 'Telkomsel', ['existing'])

    # 4) Nearest new‐infra or fallback to second‐nearest existing
    new_rec, new_dist, new_fb = get_nearest_site(lat, lon, 'Telkomsel', infra)
    if new_rec is None and second is not None:
        # use second‐nearest existing if no true new-infra
        new_rec, new_dist, new_fb = second, exist_dist, exist_fb

    if new_rec is not None:
        # pull the raw site ARPU & revenue from your site record
        raw_arpu    = float(str(new_rec['arpu']).replace(',', ''))
        raw_revenue = float(str(new_rec['revenue']).replace(',', ''))
    
        result.update({
            "newInfraSiteId":         new_rec.get('site_id'),
            "newInfraDistance_km":    new_dist,
            "newInfraPGB":            new_rec.get('pgb'),
            "rawNewInfraARPU":        raw_arpu,
            "rawNewInfraRevenue":     raw_revenue,
            "newInfraFbShare":        new_fb
        })

    else:
        result.update({
            "newInfraSiteId":      None,
            "newInfraDistance_km": None,
            "newInfraPGB":         None,
            "rawNewInfraARPU":     None,
            "rawNewInfraRevenue":  None,
            "newInfraFbShare":     None
        })
    
    # convert numpy scalars to built-in Python types
    for key, val in result.items():
        if isinstance(val, np.generic):
            result[key] = val.item()

    return jsonify(result)


from concurrent.futures import ThreadPoolExecutor

@app.route('/bulk', methods=['GET'])
def bulk_page():
    return render_template('bulk_frontend.html')

# 1) Upload CSV & get a job_id + total_rows
@app.route('/bulk_upload', methods=['POST'])
def bulk_upload():
    f = request.files.get('input_csv')
    if not f:
        return jsonify(error="No file uploaded"), 400

    df = pd.read_csv(f)
    # 1) read the checkboxes
    raw = request.form.getlist('infra') or ['existing']
    # 2) convert years to ints so they match your site_gdf dtype
    infra_list = []
    for x in raw:
        if isinstance(x, str) and x.isdigit():
            infra_list.append(int(x))
        else:
            infra_list.append(x)

    job_id = str(uuid.uuid4())
    jobs[job_id] = {'df': df, 'infra_choices': infra_list, 'results': []}
    return jsonify(job_id=job_id, total_rows=len(df))


# 2) Stream row‐by‐row progress via SSE
@app.route('/bulk_stream')
def bulk_stream():
    job_id = request.args.get('job')
    job    = jobs.get(job_id)
    if not job:
        return "Unknown job_id", 404

    df           = job['df']
    form_choices = job['infra_choices']  # same key you set in bulk_upload

    def gen():
        yield f"event: init\ndata:{len(df)}\n\n"

        for i, row in enumerate(df.itertuples(index=False), start=1):
            lat = getattr(row, 'latitude', None) or getattr(row, 'lat', None)
            lon = getattr(row, 'longitude', None) or getattr(row, 'lon', None)

            # CSV's own new_infra
            raw_inf = getattr(row, 'new_infra', None)
            csv_year = 'existing' if pd.isna(raw_inf) or str(raw_inf).strip()=='' else str(raw_inf).strip()

            # 1) nearest EXISTING site
            exist_rec, exist_dist, exist_fb = get_nearest_site(
                lat, lon, 'Telkomsel', ['existing']
            )
            # 2) second‐nearest (for fallback)
            first_rec, second_rec = get_two_nearest_sites(
                lat, lon, 'Telkomsel', ['existing']
            )

            # 3) pick your new‐infra years
            years = [y for y in form_choices if y != 'existing']
            infra_for_new = years if years else [csv_year]

            # 4) nearest NEW‐INFRA or fallback
            new_rec, new_dist, new_fb = get_nearest_site(
                lat, lon, 'Telkomsel', infra_for_new
            )
            if new_rec is None and second_rec is not None:
                new_rec, new_dist, new_fb = second_rec, exist_dist, exist_fb

            # 5) base coverage + subs logic
            base = predict(lat, lon, infra_for_new)

            # 6) merge in both site tables, using `is not None`
            base.update({
                'existingSiteId':      exist_rec.get('site_id') if exist_rec is not None else None,
                'existingDistance_km': exist_dist,
                'existingPGB':         exist_rec.get('pgb')     if exist_rec is not None else None,
                'existingARPU':        exist_rec.get('arpu')    if exist_rec is not None else None,
                'existingRevenue':     exist_rec.get('revenue') if exist_rec is not None else None,
                'existingFbShare':     exist_fb,

                'newInfraSiteId':      new_rec.get('site_id')     if new_rec is not None else None,
                'newInfraDistance_km': new_dist,
                'newInfraPGB':         new_rec.get('pgb')         if new_rec is not None else None,
                'newInfraARPU':        new_rec.get('arpu')        if new_rec is not None else None,
                'newInfraRevenue':     new_rec.get('revenue')     if new_rec is not None else None,
                'newInfraFbShare':     new_fb,
            })

            job['results'].append(base)
            yield f"event: progress\ndata:{i}\n\n"

        yield "event: done\ndata:\n\n"

    return Response(gen(), mimetype='text/event-stream')

# 3) Once done, client downloads the finished CSV
@app.route('/bulk_download')
def bulk_download():
    job_id = request.args.get('job')
    job    = jobs.get(job_id)
    if not job or not job['results']:
        return "No results for this job", 404

    # 1) pull original + predictions
    orig = job['df'].reset_index(drop=True)
    pred = pd.DataFrame(job['results'])
    out  = pd.concat([orig, pred], axis=1)

    # 2) stream as CSV
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(
      io.BytesIO(buf.getvalue().encode('utf-8')),
      mimetype='text/csv',
      as_attachment=True,
      download_name='output_results.csv'
    )


if __name__=='__main__':
    app.run(debug=True, host='0.0.0.0')
