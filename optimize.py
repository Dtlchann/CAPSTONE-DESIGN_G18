"""ColdChain — all-in-one M1–M5 optimization and sensitivity (reference-only).
Python 3.10+ | pip install numpy pandas openpyxl matplotlib
  python optimize.py
  python optimize.py --phase base --out Base_Results
  python optimize.py --phase sensitivity --reuse-base Base_Results --out Sensitivity_Results
  python optimize.py --phase all --out Experiment_Results
  python optimize.py --help

Only NSGA-II, SA-NSGA-II, and LHS-SA-NSGA-II are used. All model calculations,
search settings, independent SA scales, and sensitivity cases are unchanged
from the validated reference-only package. No external reference solution is
used for normalization or initialization. No MILP solver is called.
The only required input file is data/Model_Input.xlsx.
Editing the script or input data invalidates reuse of previous output archives.
The default run is the 30-run base case; sensitivity must be requested.
"""
from __future__ import annotations

import argparse
import re
import shutil
import copy
import csv
import hashlib
import json
import math
import random
import statistics
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, asdict
from math import inf
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "4.2-reference-algorithms"
# Fleet payload, fuel, cost and stage eligibility are read from the workbook.

# ============================================================================
# USER SETTINGS — edit these values before starting a new experiment.
# Keep the workbook in the same folder as this Python file (or pass its path).
# Scenario values and solver settings are embedded: no separate JSON required.
# ============================================================================
HERE = Path(__file__).resolve().parent
DEFAULT_SETTINGS = {'dataset': 'data/Model_Input.xlsx',
 'output_dir': 'Base_Results',
 'seeds': [201, 202, 203, 204, 205, 206, 207, 208, 209, 210],
 'config': {'population': 50,
            'budget': 20000,
            'crossover': 0.9,
            'mutation': 0.1,
            'mutation_step': 0.15,
            'lhs_fraction': 0.3,
            'lhs_mode': 'selective',
            'sa_trials': 2,
            'sa_probability': 0.25,
            'initial_temperature': 0.03,
            'final_temperature': 0.001,
            'cooling_rate': 0.95,
            'sa_step': 0.15,
            'max_generations': None,
            'macro_probability': 0.2,
            'guided_fraction': 0.4},
 'sa_scales': [30000000, 1000, 10],
 'sa_scale_note': 'Fixed, independently declared numerical scales (VND/day, kg CO2/day, h). Approximate '
                  'magnitudes, not prior solution objectives. Keep fixed throughout the experiment.',
 'scenarios': [{'id': 'S00', 'label': 'Base case', 'factor': 'none', 'value': 1.0, 'enabled': True},
               {'id': 'S01', 'label': 'Carbon cap 1100', 'factor': 'co2_cap', 'value': 1100, 'enabled': True},
               {'id': 'S02', 'label': 'Carbon cap 1025', 'factor': 'co2_cap', 'value': 1025, 'enabled': True},
               {'id': 'S03', 'label': 'Carbon cap 1000', 'factor': 'co2_cap', 'value': 1000, 'enabled': True},
               {'id': 'S04',
                'label': 'Delivery limit 9.5 h',
                'factor': 'delivery_limit',
                'value': 9.5,
                'enabled': True},
               {'id': 'S05',
                'label': 'Delivery limit 11 h',
                'factor': 'delivery_limit',
                'value': 11,
                'enabled': True},
               {'id': 'S06', 'label': 'Demand -20%', 'factor': 'demand', 'value': 0.8, 'enabled': True},
               {'id': 'S07', 'label': 'Demand +20%', 'factor': 'demand', 'value': 1.2, 'enabled': True},
               {'id': 'S08', 'label': 'DC01 only', 'factor': 'max_new_dcs', 'value': 0, 'enabled': True},
               {'id': 'S09',
                'label': 'At most 2 new DCs',
                'factor': 'max_new_dcs',
                'value': 2,
                'enabled': True}],
 'algorithms': ['NSGA-II', 'SA-NSGA-II', 'LHS-SA-NSGA-II']}


# ============================================================================
# M1 — Data preparation, model validation and objective functions
# ============================================================================

CLASSES = {'LD', 'SD'}
STAGE_VEHICLES = {stage: set(CLASSES) for stage in ('Direct','Transit_Stage1','Transit_Stage2')}


def number(value, label, *, minimum=0, maximum=None, positive=False, integer=False):
    """Reject missing, nonfinite, negative or nonintegral numerical values."""
    try:
        if isinstance(value, bool):
            raise ValueError('boolean is not a numeric parameter')
        x = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{label}: expected a number, got {value!r}') from exc
    if (not math.isfinite(x) or x < minimum or (positive and x <= 0)
            or (maximum is not None and x > maximum) or (integer and not x.is_integer())):
        raise ValueError(f'{label}: invalid value {value!r}')
    return int(x) if integer else x


def _id(value, label):
    if pd.isna(value) or not str(value).strip():
        raise ValueError(f'{label}: missing ID/text')
    return str(value).strip()


def _records(df, key, expected=None):
    result = {}
    for row in df.dropna(how='all').to_dict('records'):
        k = _id(row[key], key)
        if k in result:
            raise ValueError(f'{key}: duplicate {k}')
        result[k] = row
    if expected is not None and set(result) != expected:
        raise ValueError(f'{key}: missing {sorted(expected-set(result))}; unexpected {sorted(set(result)-expected)}')
    return result


def _metadata(row):
    # Keep source flags, notes and original values (including non-model columns).
    return {k: None if pd.isna(v) else v for k, v in row.items()}


def _matrix(df, ids, name):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    rows = _records(df, 'From_ID', ids)
    if set(df.columns) != ids | {'From_ID'} or len(df.columns) != len(ids)+1:
        raise ValueError(f'{name}: invalid matrix columns')
    result = {(a,b): number(row[b], f'{name}[{a},{b}]') for a,row in rows.items() for b in sorted(ids)}
    for a in ids:
        if abs(result[a,a]) > 1e-8:
            raise ValueError(f'{name}: nonzero diagonal at {a}')
    return result


def load_inputs(excel_path: str, *, strict_network: bool = True) -> dict:
    """Load the synchronized workbook; discover entity sheets by prefix, not fixed counts."""
    sheets = ['Model_Controls','Fleet_Diesel_Only','Allowed_Arcs','Nodes','Distance_All_km','Time_All_h','Demand_Method','DC_Lease_Method']
    with pd.ExcelFile(Path(excel_path), engine='openpyxl') as xls:
        aliases={}
        for key,prefix,suffix in [('supply','Supply_',''),('demand','Demand_','_Stores'),('dc','DC_','_Parameters')]:
            matches=[n for n in xls.sheet_names if n.startswith(prefix) and n.endswith(suffix) and n[len(prefix):len(n)-len(suffix) if suffix else None].isdigit()]
            if len(matches)!=1: raise ValueError(f'Expected one {key} data sheet; found {matches}')
            aliases[key]=matches[0]
        missing=set(sheets)-set(xls.sheet_names)
        if missing: raise ValueError(f'Missing V3 sheets: {sorted(missing)}')
        data={n:pd.read_excel(xls,sheet_name=n) for n in sheets}
        data.update({k:pd.read_excel(xls,sheet_name=n) for k,n in aliases.items()})
    try:
        return _normalize(data, strict_network)
    except KeyError as exc:
        raise ValueError(f'Missing required column or parameter: {exc}') from exc


def _normalize(data, strict_network):
    raw = _records(data['Model_Controls'], 'Parameter')
    def ctrl(k, **kw):
        return number(raw[k]['Value'], k, **kw)
    names = {'days_per_month':'Days_per_month','fx_vnd_usd':'FX_VND_per_USD',
             'diesel_price':'Diesel_price_VND_per_L','elec_price':'Electricity_price_VND_per_kWh',
             'grid_ef':'Grid_EF_kgCO2_per_kWh','diesel_ef':'Diesel_EF_kgCO2_per_L',
             'alpha':'Spoilage_alpha_per_hour','price_M':'Product_value_VND_per_kg',
             'dir_handling':'Direct_handling_VND_per_kg','co2_cap':'CO2_cap_kg_per_day',
             'max_h':'Delivery_limit_hours','service_h':'Service_time_per_stop_h',
             'loading_h':'Loading_h','inbound_unload_h':'Inbound_unload_h','drive_cap':'Drive_cap_h','duty_cap':'Duty_cap_h','rest_interval':'Rest_interval_h','rest_allowance':'Rest_allowance_h','diesel_ef_tj':'Diesel_EF_kgCO2_per_TJ',
             'diesel_density':'Diesel_density_kg_per_L','diesel_lhv':'Diesel_LHV_MJ_per_kg'}
    controls = {k: ctrl(v, positive=k in {'days_per_month','fx_vnd_usd','max_h','diesel_density','diesel_lhv','drive_cap','duty_cap','rest_interval'},
                        minimum=0) for k,v in names.items()}
    derived_ef = controls['diesel_ef_tj']*controls['diesel_density']*controls['diesel_lhv']/1e6
    if not math.isclose(controls['diesel_ef'], derived_ef, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError('Diesel EF per litre inconsistent with density, LHV and EF per TJ')
    # These two policies come from revised report, not company measurements.
    controls['max_new_dcs'] = ctrl('Max_new_DCs',integer=True)
    controls['strict_clock'] = True
    if raw['Return_mode']['Value']!='DIRECTED_OSRM' or raw['Facility_rent_mode']['Value']!='FIXED_RENT_COLUMN': raise ValueError('V3 return/rent rules required')
    controls['vehicle_compatibility'] = {stage: set() for stage in STAGE_VEHICLES}
    suppliers, stores, dcs, vehicles = {}, {}, {}, {}
    def val(row, key, ident, **kw):
        return number(row[key], f'{ident}.{key}', **kw)
    for i,row in _records(data['supply'],'Supplier_ID').items():
        suppliers[i] = {'name':_id(row['Supplier_Name'],i),'cap':val(row,'Available_kg_day',i),'source':_metadata(row)}
    for k,row in _records(data['demand'],'Store_ID').items():
        stores[k] = {'name':_id(row['Store_Name'],k),'demand':val(row,'Demand_kg_day',k),'source':_metadata(row)}
    for j,row in _records(data['dc'],'DC_ID').items():
        rent=val(row,'Fixed_Rent_VND_day',j)
        dcs[j] = {'name':_id(row['DC_Name'],j),'cap':val(row,'Throughput_Cap_kg_day',j),
                  'storage_cap':val(row,'Storage_Cap_kg',j),'rent':rent,
                  'legacy_rent':val(row,'Legacy_Area_m2_reference',j)*val(row,'Legacy_Rate_USD_m2_reference',j)*controls['fx_vnd_usd']/controls['days_per_month'],
                  'handling':val(row,'Handling_VND_kg',j),'cool_kwh':val(row,'Cooling_kWh_kg',j),
                  'is_mandatory':str(row['Status']).strip().lower().startswith('existing'),'source':_metadata(row)}
    if not any(d['is_mandatory'] for d in dcs.values()): raise ValueError('At least one existing DC required')
    if controls['max_new_dcs']>sum(not d['is_mandatory'] for d in dcs.values()): raise ValueError('Max_new_DCs exceeds candidate count')
    lease=_records(data['DC_Lease_Method'],'DC',set(dcs))
    for j,d in dcs.items():
        if not math.isclose(val(lease[j],'Daily rent VND',j),d['rent'],abs_tol=1): raise ValueError(f'{j}: lease cost mismatch')
        if not math.isclose(val(lease[j],'Throughput kg/day',j),d['cap'],abs_tol=1e-5): raise ValueError(f'{j}: lease throughput mismatch')
    demand_method={str(r['Store']):r for r in data['Demand_Method'].dropna(subset=['Store']).to_dict('records') if str(r['Store']) in stores}
    for k,d in stores.items():
        d['legacy_demand']=val(demand_method[k],'Legacy kg/day',k)
        d['weighted_demand']=val(demand_method[k],'Pure weighted kg',k)
    for v,row in _records(data['Fleet_Diesel_Only'],'Vehicle_ID',CLASSES).items():
        if _id(row['Fuel'],v).lower() != 'diesel':
            raise ValueError(f'{v}: only diesel trucks allowed')
        vehicles[v] = {'class':_id(row['Class'],v),'payload':val(row,'Payload_kg',v,positive=True),
                       'n':val(row,'Fleet_n',v,integer=True),'trips':val(row,'Trips_per_day',v,integer=True),
                       'trac_L':val(row,'Traction_diesel_L_km',v),'cool_L':val(row,'Aux_cooling_diesel_L_h',v),
                       'fix_cost':val(row,'Fixed_VND_trip',v),'rep_cost':val(row,'Repair_VND_km',v),
                       'payload_L_kg_km':None,'source':_metadata(row)}
        vehicles[v]['workbook_payload'] = vehicles[v]['payload']
        stages = {x.strip() for x in _id(row['Allowed_stages'], v).split(';')}
        if stages != set(STAGE_VEHICLES):
            raise ValueError(f'{v}: synchronized model requires eligibility in all three stages')
        for stage in stages:
            controls['vehicle_compatibility'][stage].add(v)
        key = 'Large_vehicle_daily_trips' if v=='LD' else 'Small_vehicle_daily_trips'
        if key in raw and ctrl(key,integer=True) != vehicles[v]['trips']:
            raise ValueError(f'{v}: duplicate trip limits disagree between sheets')
    SUPPLIERS,DCS,STORES=set(suppliers),set(dcs),set(stores)
    ids=SUPPLIERS|DCS|STORES
    if len(ids)!=sum(map(len,(SUPPLIERS,DCS,STORES))): raise ValueError("Overlapping node IDs")
    nodes = {}
    for k,row in _records(data['Nodes'],'Node_ID',ids).items():
        expected = 'Supplier' if k in SUPPLIERS else 'DC' if k in DCS else 'Store'
        if _id(row['Node_Type'],k) != expected:
            raise ValueError(f'{k}: invalid node type')
        nodes[k] = {'lat':val(row,'Latitude',k,minimum=-90,maximum=90),
                    'lon':val(row,'Longitude',k,minimum=-180,maximum=180),
                    'type':expected,'name':_id(row['Name'],k),'source':_metadata(row)}
    distance = _matrix(data['Distance_All_km'],ids,'Distance_All_km')
    time = _matrix(data['Time_All_h'],ids,'Time_All_h')
    allowed = {(a,b):t for A,B,t in [(SUPPLIERS,STORES,'Supplier-Store'),(SUPPLIERS,DCS,'Supplier-DC'),
                  (DCS,STORES,'DC-Store'),(STORES,DCS,'Store-DC'),(STORES,STORES,'Store-Store')]
               for a in A for b in B if a!=b}
    arcs = {}
    for row in data['Allowed_Arcs'].to_dict('records'):
        a,b = _id(row['From_ID'],'From_ID'),_id(row['To_ID'],'To_ID')
        key = (a,b)
        if key in arcs or key not in allowed or row['Arc_Type']!=allowed[key]:
            raise ValueError(f'Invalid or duplicate arc: {key}')
        km,h = val(row,'Distance_km',key),val(row,'Travel_Time_h',key)
        if not math.isclose(km,distance[key],abs_tol=0.0011) or not math.isclose(h,time[key],abs_tol=0.0002):
            raise ValueError(f'{key}: arc metrics disagree with matrices')
        arcs[key] = {'km':km,'h':h,'type':allowed[key],'source':_metadata(row)}
    if strict_network and set(arcs)!=set(allowed):
        raise ValueError(f'Missing {len(set(allowed)-set(arcs))} required arcs')
    if sum(x['cap'] for x in suppliers.values())+1e-6 < sum(x['demand'] for x in stores.values()):
        raise ValueError('Total available supply is below total demand')
    return {'suppliers':suppliers,'dcs':dcs,'stores':stores,'vehicles':vehicles,'arcs':arcs,
            'controls':controls,'nodes':nodes,'distance_matrix':distance,'time_matrix':time,
            'provenance':{'Model_Controls':{k:_metadata(r) for k,r in raw.items()},
            'policy_source':'Synchronized workbook: net cargo payload, reference-based fuel and assumed vehicle costs; both classes eligible in all stages'}}

# Objective functions and dispatch feasibility

Q_TOL = 1e-6  # kg, for floating-point reconciliation
METRIC_TOL = 1e-4


class InfeasibleSolution(ValueError):
    """Invalid decoded dispatch or violation of daily model constraints."""
    def __init__(self, message, objectives=None, violations=None):
        super().__init__(message)
        self.objectives = objectives
        self.violations = violations or {}


def _require(ok, message):
    if not ok:
        raise InfeasibleSolution(message)


def _same(a,b,tol=Q_TOL):
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=tol)


def _num(value, label, **kw):
    try:
        return number(value,label,**kw)
    except ValueError as exc:
        raise InfeasibleSolution(str(exc)) from exc


def daily_rent(dc, ctrl):
    return _num(dc['rent'],'fixed daily rent')


def break_h(drive, ctrl):
    # Same conservative allowance as the workbook; not a legal driver roster.
    return max(0,math.ceil(drive/ctrl['rest_interval']-1e-10)-1)*ctrl['rest_allowance']


def route_metrics(inputs, stage, route):
    ctrl=inputs['controls']; D=inputs['distance_matrix']; H=inputs['time_matrix']
    pairs=list(zip(route,route[1:])); first,last=route[0],route[-1]
    forward=pairs[:-1] if stage=='Transit_Stage2' else pairs
    back=pairs[-1] if stage=='Transit_Stage2' else (last,first)
    d=sum(D[p] for p in forward); h=sum(H[p] for p in forward); rev=H[back]
    n=len(forward); service=ctrl['inbound_unload_h'] if stage=='Transit_Stage1' else ctrl['service_h']
    out=ctrl['loading_h']+h+break_h(h,ctrl)+n*service
    drive=h+rev
    duty=out+rev+break_h(rev,ctrl)+(ctrl['rest_allowance'] if drive>ctrl['rest_interval'] else 0.)
    return d+D[back],drive,out,duty


def route_ok(inputs,stage,route):
    c=inputs['controls']; _,drive,out,duty=route_metrics(inputs,stage,route)
    return drive<=c['drive_cap']+TOL and duty<=c['duty_cap']+TOL and out<=c['max_h']+TOL


def build_trip(inputs, *, stage, vehicle_id, route, flow_kg, store_deliveries=(), trip_id=None):
    ctrl,arcs=inputs['controls'],inputs['arcs']
    _require(stage in ctrl['vehicle_compatibility'] and vehicle_id in ctrl['vehicle_compatibility'][stage], 'Vehicle/stage incompatible')
    route=list(route);w=_num(flow_kg,'flow_kg',positive=True)
    _require(w<=inputs['vehicles'][vehicle_id]['payload']+Q_TOL,'Truck payload exceeded')
    _require(len(route)>=2,'Route needs origin and destination')
    first,last=route[0],route[-1]
    if stage=='Direct':
        _require(len(route)==2 and first in inputs['suppliers'] and last in inputs['stores'],'Invalid direct route');stops=[last];dc_id=None
    elif stage=='Transit_Stage1':
        _require(len(route)==2 and first in inputs['suppliers'] and last in inputs['dcs'],'Invalid inbound route');stops=[];dc_id=last
    else:
        stops=route[1:-1];dc_id=first
        _require(len(route)>=3 and first in inputs['dcs'] and last==first and all(k in inputs['stores'] for k in stops) and len(stops)==len(set(stops)),'Invalid DC outbound route')
    pairs=list(zip(route,route[1:]));_require(all(p in arcs for p in pairs),'Route uses unavailable arc')
    supplied=list(store_deliveries);_require([d['store_id'] for d in supplied]==stops,'Store deliveries must match route')
    km,drive,out,duty=route_metrics(inputs,stage,route)
    _require(drive<=ctrl['drive_cap']+Q_TOL and duty<=ctrl['duty_cap']+Q_TOL,'Individual trip drive/duty cap exceeded')
    deliveries=[];elapsed_drive=0.
    for idx,(p,d) in enumerate(zip(pairs,supplied),1):
        elapsed_drive+=inputs['time_matrix'][p];arrival=ctrl['loading_h']+elapsed_drive+break_h(elapsed_drive,ctrl)+idx*ctrl['service_h']
        qty=_num(d['qty_kg'],'delivery quantity',positive=True)
        if 'arrival_h' in d: _require(_same(d['arrival_h'],arrival,METRIC_TOL),'Delivery time mismatch')
        deliveries.append({'store_id':d['store_id'],'qty_kg':qty,'arrival_h':arrival})
    if stage!='Transit_Stage1': _require(_same(sum(d['qty_kg'] for d in deliveries),w),'Trip load mismatch')
    result={'stage':stage,'vehicle_id':vehicle_id,'dc_id':dc_id,'from_id':first,'to_id':last,'route':route,'flow_kg':w,
            'roundtrip_km':km,'outbound_h':out,'cooling_h':out,'driving_h':drive,'cycle_duty_h':duty,'store_deliveries':deliveries}
    if trip_id is not None: result['trip_id']=trip_id
    return result


def compatible_pair(a,b,c):
    return a['from_id']==b['from_id'] and a['vehicle_id']==b['vehicle_id'] and a['driving_h']+b['driving_h']<=c['drive_cap']+TOL and a['cycle_duty_h']+b['cycle_duty_h']+c['rest_allowance']<=c['duty_cap']+TOL


def assign_fleet(trips, inputs, inbound_ready=None):
    """Exact maximum pair matching for <=2 trips/day, grouped by class/origin.
    If strict_clock is enabled, paired outbound routes also have to meet the DC deadline.
    """
    c=inputs['controls'];ready=dict(inbound_ready or {});groups=defaultdict(list);counts=Counter();schedule=[]
    for r in trips: groups[r['vehicle_id'],r['from_id']].append(r)
    for (v,origin),rr in sorted(groups.items(),key=lambda item:(item[0][1] in inputs['dcs'],item[0])):
        rr=sorted(rr,key=lambda r:r['trip_id']);n=len(rr);limit=inputs['vehicles'][v]['trips']
        _require(limit in (1,2),'Fleet pairing supports one or two trips per vehicle')
        def pair_order(i,j):
            a,b=rr[i],rr[j]
            if not compatible_pair(a,b,c):return None
            if c['strict_clock'] and a['stage']=='Transit_Stage2':
                z=ready.get(origin,0.)
                opts=[(x,y) for x,y in [(i,j),(j,i)] if z+rr[x]['outbound_h']<=c['max_h']+TOL and z+rr[x]['cycle_duty_h']+c['rest_allowance']+rr[y]['outbound_h']<=c['max_h']+TOL]
                if not opts:return None
                return min(opts,key=lambda p:max(rr[p[0]]['outbound_h'],rr[p[0]]['cycle_duty_h']+c['rest_allowance']+rr[p[1]]['outbound_h']))
            # If a supplier vehicle shares inbound/direct duties, prioritize inbound readiness.
            def order_key(p):
                x,y=rr[p[0]],rr[p[1]]
                start_y=x['cycle_duty_h']+c['rest_allowance']
                inbound_finish=[r['outbound_h']+start for r,start in ((x,0.),(y,start_y)) if r['stage']=='Transit_Stage1']
                return (max(inbound_finish,default=0.),sum(inbound_finish),max(x['outbound_h'],start_y+y['outbound_h']))
            return min([(i,j),(j,i)],key=order_key)
        orders={(i,j):pair_order(i,j) for i in range(n) for j in range(i+1,n)} if limit==2 else {}
        @lru_cache(None)
        def match(mask):
            if not mask:return ()
            i=(mask&-mask).bit_length()-1;rest=mask^(1<<i);best=()
            for j in range(i+1,n):
                if rest&(1<<j) and orders.get((i,j)) is not None:
                    cand=(orders[i,j],)+match(rest^(1<<j))
                    if len(cand)>len(best):best=cand
                    if len(best)==mask.bit_count()//2:return best
            alt=match(rest)
            return alt if len(alt)>len(best) else best
        pairs=match((1<<n)-1) if limit==2 else ();used={i for p in pairs for i in p}
        patterns=list(pairs)+[(i,) for i in range(n) if i not in used]
        for pattern in patterns:
            counts[v]+=1; clock=0.
            for seq,i in enumerate(pattern,1):
                r=rr[i];start=clock+(c['rest_allowance'] if seq>1 else 0.)
                clock=start+r['cycle_duty_h']
                if r['stage']=='Transit_Stage1' and c['strict_clock']:
                    ready[r['dc_id']]=max(ready.get(r['dc_id'],0.),start+r['outbound_h'])
                schedule.append({'trip_id':r['trip_id'],'vehicle_id':f'{v}-{counts[v]:02d}','origin':origin,'sequence':seq,
                    'relative_start_h':start,'relative_end_h':clock,'driving_h':r['driving_h'],
                    'clock_start_h':start+(ready.get(origin,0.) if r['stage']=='Transit_Stage2' else 0.),
                    'clock_end_h':clock+(ready.get(origin,0.) if r['stage']=='Transit_Stage2' else 0.)})
    excess={f'{v}_fleet':(counts[v]-veh['n'])/max(1,veh['n']) for v,veh in inputs['vehicles'].items() if counts[v]>veh['n']}
    if excess:raise InfeasibleSolution('Fleet: same-origin daily vehicle count exceeded',violations=excess)
    return schedule,{v:counts[v] for v in inputs['vehicles']}


def _canonical(leg,inputs):
    try:
        stage=leg['stage']
        route=leg.get('route')
        # Compatibility for old point-to-point records with explicit endpoints.
        if route is None:
            _require(stage in {'Direct','Transit_Stage1'},'Stage2 requires complete DC-store-...-DC route')
            route=[leg['from_id'],leg['to_id']]
        out=build_trip(inputs,stage=stage,vehicle_id=leg['vehicle_id'],route=route,
                       flow_kg=leg['flow_kg'],store_deliveries=leg.get('store_deliveries',()),trip_id=leg.get('trip_id'))
        for key in ('roundtrip_km','outbound_h','cooling_h'):
            if key in leg:
                _require(_same(_num(leg[key],key),out[key],METRIC_TOL),f'{key}: inconsistent with revised route convention')
        for key in ('from_id','to_id','dc_id'):
            if key in leg:
                _require(leg[key]==out[key],f'{key}: inconsistent with route')
        return out
    except (KeyError,TypeError) as exc:
        raise InfeasibleSolution(f'Malformed dispatch: {exc}') from exc


def evaluate_details(legs: list, inputs: dict, *, enforce_caps=True) -> dict:
    """Validate aggregate dispatch feasibility and return component breakdowns.

    If enforce_caps=False, only the time/CO2 caps are relaxed; their violations
    remain in the result. Other malformed/infeasible plans always raise.
    Supplier-specific q_ijk linkage and chromosome consistency remain M2 tasks.
    """
    ctrl,vehicles,dcs=inputs['controls'],inputs['vehicles'],inputs['dcs']
    _require(isinstance(legs,(list,tuple)),'legs must be a list of complete trips')
    trips=[_canonical(leg,inputs) for leg in legs]
    for idx,r in enumerate(trips):
        if 'trip_id' not in r:r['trip_id']=f'AUTO{idx+1:04d}'
    trip_ids=[r['trip_id'] for r in trips if 'trip_id' in r]
    _require(len(trip_ids)==len(set(trip_ids)),'Duplicate trip_id')
    supply=defaultdict(float); demand=defaultdict(float); inbound=defaultdict(float)
    outbound=defaultdict(float); inbound_max=defaultdict(float); direct=defaultdict(float)
    dispatches=Counter(); active={j for j,d in dcs.items() if d['is_mandatory']}
    for r in trips:
        stage,j,w=r['stage'],r['dc_id'],r['flow_kg']
        dispatches[r['vehicle_id']]+=1
        if stage in {'Direct','Transit_Stage1'}: supply[r['from_id']]+=w
        if j is not None: active.add(j)
        if stage=='Transit_Stage1':
            inbound[j]+=w; inbound_max[j]=max(inbound_max[j],r['outbound_h'])
        if stage=='Transit_Stage2': outbound[j]+=w
        for d in r['store_deliveries']:
            k=d['store_id']; demand[k]+=d['qty_kg']
            if stage=='Direct': direct[k]+=d['qty_kg']
    for k,s in inputs['stores'].items():
        _require(_same(demand[k],s['demand']),f'{k}: demand mismatch {demand[k]} vs {s["demand"]}')
    for i,s in inputs['suppliers'].items():
        _require(supply[i]<=s['cap']+Q_TOL,f'{i}: supplier capacity exceeded')
    for j,d in dcs.items():
        _require(_same(inbound[j],outbound[j]),f'{j}: inbound/outbound mass imbalance')
        _require(inbound[j]<=d['cap']+Q_TOL,f'{j}: throughput capacity exceeded')
    _require(sum(not dcs[j]['is_mandatory'] for j in active)<=ctrl['max_new_dcs'],'Too many candidate DCs')
    for v,veh in vehicles.items():
        _require(dispatches[v]<=veh['n']*veh['trips'],f'{v}: daily dispatch limit exceeded')
    schedule, fleet_used=assign_fleet(trips,inputs,inbound_max)
    starts={r['trip_id']:r['relative_start_h'] for r in schedule}
    if ctrl['strict_clock']:
        for r in trips:
            if r['stage']=='Transit_Stage1':
                inbound_max[r['dc_id']]=max(inbound_max[r['dc_id']],starts[r['trip_id']]+r['outbound_h'])
    clock_times={k:0. for k in inputs['stores']}
    # Cost definitions follow report revised p.46. Fuel extension B_v is not calibrated.
    cost={k:0.0 for k in ('facility','dc_handling','transport','refrigeration','spoilage')}
    emissions={'truck':0.0,'dc_grid':0.0}
    store_times={k:0.0 for k in inputs['stores']}; fuel=0.0; dc_kwh=0.0; spoil_kg=0.0
    for j in sorted(active):
        dc=dcs[j]; cost['facility']+=daily_rent(dc,ctrl)
        cost['dc_handling']+=inbound[j]*dc['handling']
        dc_kwh+=inbound[j]*dc['cool_kwh']
    cost['refrigeration']+=dc_kwh*ctrl['elec_price']
    emissions['dc_grid']=dc_kwh*ctrl['grid_ef']
    for r in trips:
        veh=vehicles[r['vehicle_id']]; stage=r['stage']
        _require(veh.get('payload_L_kg_km') is None,'B_v extension is not implemented; do not assign an uncalibrated coefficient')
        traction=r['roundtrip_km']*veh['trac_L']; cooling=r['cooling_h']*veh['cool_L']
        fuel+=traction+cooling
        cost['transport']+=veh['fix_cost']+veh['rep_cost']*r['roundtrip_km']+ctrl['diesel_price']*traction
        cost['refrigeration']+=ctrl['diesel_price']*cooling
        if stage=='Direct': cost['transport']+=r['flow_kg']*ctrl['dir_handling']
        for d in r['store_deliveries']:
            k=d['store_id']; tau=d['arrival_h']+(inbound_max[r['dc_id']] if stage=='Transit_Stage2' else 0.0)
            clock_tau=tau+starts.get(r.get('trip_id'),0.)
            clock_times[k]=max(clock_times[k],clock_tau)
            if ctrl['strict_clock'] and stage=='Transit_Stage2': tau=clock_tau
            store_times[k]=max(store_times[k],tau)
            spoil_kg+=d['qty_kg']*(-math.expm1(-ctrl['alpha']*tau))
    emissions['truck']=fuel*ctrl['diesel_ef']; cost['spoilage']=spoil_kg*ctrl['price_M']
    C,E,T=sum(cost.values()),sum(emissions.values()),max(store_times.values(),default=0.0)
    _require(all(math.isfinite(x) and x>=0 for x in (C,E,T)),'Nonfinite or negative objectives')
    violations={k:v for k,v in {'co2_kg_day':max(0.0,E-ctrl['co2_cap']),
                                'delivery_h':max(0.0,T-ctrl['max_h'])}.items() if v>1e-8}
    if enforce_caps and violations:
        raise InfeasibleSolution(f'Objective caps violated: {violations}',objectives=(C,E,T),violations={k:v/max(1e-12,ctrl['co2_cap'] if k=='co2_kg_day' else ctrl['max_h']) for k,v in violations.items()})
    total_demand=sum(s['demand'] for s in inputs['stores'].values())
    return {'objectives':(round(C,2),round(E,6),round(T,6)),'feasible':not violations,'violations':violations,
            'cost_breakdown':cost,'emission_breakdown':emissions,'fuel_L':fuel,'dc_kwh':dc_kwh,
            'spoilage_equivalent_kg':spoil_kg,'store_max_delivery_h':store_times,
            'fleet_used':fleet_used,'vehicle_schedule':schedule,'calendar_completion_h':clock_times,
            'max_calendar_completion_h':max(clock_times.values(),default=0.),'strict_clock':ctrl['strict_clock'],
            'active_dcs':sorted(active),'dc_throughput_kg':{j:inbound[j] for j in dcs},
            'dispatches_by_class':{v:dispatches[v] for v in vehicles},
            'direct_share_by_store':{k:direct[k]/s['demand'] if s['demand']>0 else None for k,s in inputs['stores'].items()},
            'direct_share_network':sum(direct.values())/total_demand if total_demand>0 else None}


def evaluate(legs: list, inputs: dict) -> tuple:
    """Drop-in objective signature: return (C,E,T) for a feasible daily dispatch plan.

    Raises InfeasibleSolution for invalid plans. M3 must catch and reject/repair,
    not rank these plans as feasible. See evaluate_details for diagnostics.
    """
    return evaluate_details(legs,inputs)['objectives']

# ============================================================================
# M2 — Chromosome encoding, constructive decoding and repair
# ============================================================================

EPS = 1e-8
TOL = 1e-6


# 1. Chromosome schema / initialization

def chromosome_schema(inputs):
    """Ordered named gene groups; keys are documented and stable by sorted IDs."""
    I, J, K = (sorted(inputs[s]) for s in ('suppliers', 'dcs', 'stores'))
    candidates = [j for j in J if not inputs['dcs'][j]['is_mandatory']]
    return {
        'facility': candidates,
        'direct_preference': K,
        'store_priority': K,
        'dc_preference': [(j, k) for j in J for k in K],
        'inbound_supplier': [(j, i) for j in J for i in I],
        'direct_supplier': [(k, i) for k in K for i in I],
        'stop_priority': [(j, k) for j in J for k in K],
        'route_split': [(j, k) for j in J for k in K],
        'supplier_distance_bias': ['inbound', 'direct'],
        'route_distance_bias': J,
        'vehicle_direct': K,
        'vehicle_inbound': J,
        'vehicle_outbound': J,
    }


def dimension(inputs):
    return sum(map(len, chromosome_schema(inputs).values()))


def _normalize_genes(genes, inputs):
    """Repair finite out-of-range keys; reject wrong dimensions/nonfinite keys."""
    if len(genes) != dimension(inputs):
        raise InfeasibleSolution('Chromosome dimension mismatch')
    try:
        g = tuple(float(v) for v in genes)
    except (ValueError, TypeError, OverflowError) as exc:
        raise InfeasibleSolution('Invalid chromosome gene') from exc
    if not all(math.isfinite(v) for v in g):
        raise InfeasibleSolution('Nonfinite chromosome gene')
    return tuple(min(1.0, max(0.0, v)) for v in g)


def _unpack(genes, inputs):
    genes = _normalize_genes(genes, inputs)
    result = {}; offset = 0
    for name, keys in chromosome_schema(inputs).items():
        result[name] = dict(zip(keys, genes[offset:offset + len(keys)]))
        offset += len(keys)
    return result


def random_initializer(inputs, seed):
    rng = random.Random(seed)
    return tuple(rng.random() for _ in range(dimension(inputs)))


def lhs_decoder(lhs_row, inputs, seed=None):
    """LHS coordinates map directly to normalized random keys; seed unused."""
    return _normalize_genes(lhs_row, inputs)


def crossover_fn(a, b, rng, probability=0.9):
    if len(a) != len(b):
        raise ValueError('Parent lengths differ')
    if not 0 <= probability <= 1:
        raise ValueError('Invalid crossover probability')
    if rng.random() >= probability:
        return tuple(a), tuple(b)
    c, d = [], []
    for x, y in zip(a, b):
        t = rng.random()
        c.append(t*x + (1-t)*y); d.append((1-t)*x + t*y)
    return tuple(c), tuple(d)


def mutation_fn(chromosome, rng, probability=0.1, step=0.15):
    if not 0 <= probability <= 1 or not math.isfinite(step) or step <= 0:
        raise ValueError('Invalid mutation configuration')
    return tuple(min(1., max(0., x+rng.gauss(0., step))) if rng.random() < probability else x
                 for x in chromosome)


def neighbor_fn(chromosome, rng, step=0.15):
    """Callback for split M3: perturb one key, occasionally two."""
    out = list(chromosome)
    if not out:
        raise ValueError('Empty chromosome')
    for j in rng.sample(range(len(out)), min(len(out), 2 if rng.random()<0.25 else 1)):
        out[j] = min(1., max(0., out[j] + rng.gauss(0., step)))
    return tuple(out)


def gene_spans(inputs):
    spans = {}; offset = 0
    for name, keys in chromosome_schema(inputs).items():
        spans[name] = dict(zip(keys, range(offset, offset+len(keys))))
        offset += len(keys)
    return spans


def strategic_lhs_columns(inputs):
    """Adapt selective LHS to Company X's random keys, not the paper's segment IDs.
    Facility, direct/transit and supplier/DC allocation choices are stratified.
    Vehicle-type genes are also stratified for flexible diesel fleet selection.
    Routing and remaining priorities are randomly initialized.
    """
    spans = gene_spans(inputs)
    return tuple(i for name in ('facility','direct_preference','dc_preference',
                                'inbound_supplier','direct_supplier','vehicle_direct','vehicle_inbound','vehicle_outbound')
                 for i in spans[name].values())


def neighbor(genes, inputs, rng, step=0.1, legs=None):
    """Plan-aware SA moves in the random-key space; never change model constraints.
    Prefer active flows and routes when available, to avoid perturbing unused keys.
    Moves are exploratory and may increase or decrease direct share or objectives.
    """
    g=list(genes); spans=gene_spans(inputs)
    I,J,K=(sorted(inputs[x]) for x in ('suppliers','dcs','stores'))
    legs=legs or []
    inbound=[r for r in legs if r['stage']=='Transit_Stage1']
    direct=[r for r in legs if r['stage']=='Direct']
    outbound=[r for r in legs if r['stage']=='Transit_Stage2']
    active=sorted({r['dc_id'] for r in inbound+outbound})
    multi=[r for r in outbound if len(r['route'])>3]
    moves=['allocation','allocation','allocation','supplier','priority','bias','vehicle','vehicle']
    if spans['facility']: moves.append('facility')
    if outbound: moves.append('split')
    if multi: moves.extend(['route','route'])
    if len(active)>1: moves.append('dc')
    move=rng.choice(moves)

    def perturb(i):
        x=(g[i]+rng.gauss(0.,step))%2.
        g[i]=x if x<=1. else 2.-x

    def swap_or_perturb(indices):
        if len(indices)>1 and rng.random()<.75:
            a,b=rng.sample(indices,2);g[a],g[b]=g[b],g[a]
        else: perturb(rng.choice(indices))

    if move=='facility':
        # Explicitly switch candidate status rather than flip an unused key.
        keys=spans['facility'];target=rng.choice(list(keys));idx=keys[target]
        g[idx]=rng.uniform(.51,1.) if g[idx]<=.5 else rng.uniform(0.,.49)
        if rng.random()<.5 and len(keys)>1:
            other=rng.choice([j for j in keys if j!=target]);g[keys[other]]=rng.uniform(.51,1.) if g[idx]<=.5 else rng.uniform(0.,.49)
    elif move=='allocation':
        # Symmetric perturbation; occasional boundary values allow pure strategies.
        for k in rng.sample(K,min(len(K),rng.choice((1,2,3)))):
            i=spans['direct_preference'][k]
            if rng.random()<.25:g[i]=rng.choice((0.,1.))
            else:perturb(i)
    elif move=='supplier':
        pool=inbound+direct
        if pool:
            r=rng.choice(pool); origin,dest=r['route'][:2]
            group='inbound_supplier' if r['stage']=='Transit_Stage1' else 'direct_supplier'
            bias='inbound' if group=='inbound_supplier' else 'direct'
            options=[i for i in I if i!=origin and (i,dest) in inputs['arcs']]
            if options:
                # Favor alternative nearby suppliers; repair will respect actual supply.
                ranked=sorted(options,key=lambda i:(inputs['arcs'][i,dest]['km'],i))
                alternative=rng.choice(ranked[:min(4,len(ranked))])
                g[spans[group][dest,origin]]=rng.uniform(.8,1.)
                g[spans[group][dest,alternative]]=rng.uniform(0.,.2)
                # Bias range is unchanged in the decoder; move toward more weight on priorities.
                g[spans['supplier_distance_bias'][bias]]=rng.uniform(0.,.3)
            else:perturb(spans['direct_preference'][rng.choice(K)])
        else:perturb(spans['direct_preference'][rng.choice(K)])
    elif move=='dc':
        r=rng.choice(outbound);j=r['dc_id'];k=rng.choice(r['route'][1:-1])
        alt=rng.choice([a for a in active if a!=j])
        g[spans['dc_preference'][j,k]]=rng.uniform(.8,1.)
        g[spans['dc_preference'][alt,k]]=rng.uniform(0.,.2)
    elif move=='route':
        r=rng.choice(multi);j=r['dc_id']; stops=list(r['route'][1:-1])
        a,b=sorted(rng.sample(range(len(stops)),2));stops[a],stops[b]=stops[b],stops[a]
        for rank,k in enumerate(stops):g[spans['stop_priority'][j,k]]=(rank+.5)/len(stops)
        g[spans['route_distance_bias'][j]]=rng.uniform(0.,.2)
    elif move=='split':
        r=rng.choice(outbound);j=r['dc_id'];k=rng.choice(r['route'][1:-1]);i=spans['route_split'][j,k]
        g[i]=rng.uniform(.91,1.) if g[i]<=.9 else rng.uniform(0.,.89)
    elif move=='vehicle':
        group=rng.choice(('vehicle_direct','vehicle_inbound','vehicle_outbound'));i=rng.choice(list(spans[group].values()));g[i]=1.-g[i]
    elif move=='priority':
        swap_or_perturb(list(spans['store_priority'].values()))
    else:
        indices=list(spans['supplier_distance_bias'].values())+[spans['route_distance_bias'][j] for j in active]
        perturb(rng.choice(indices))
    if tuple(g)==tuple(genes):perturb(spans['direct_preference'][rng.choice(K)])
    return tuple(g)

# 2. Constructive repair / decode flow allocation

def _near_rank(options, distance, priority, bias):
    """Combine geographic proximity and chromosome priority, lower is better."""
    options = list(options)
    if not options: return []
    ds = {o: distance(o) for o in options}
    lo, hi = min(ds.values()), max(ds.values())
    return sorted(options, key=lambda o: (bias*((ds[o]-lo)/(hi-lo) if hi>lo else 0.)
                                          +(1-bias)*priority(o), ds[o], o))


def _require_structure(ok, message, *, deficit=None, scale=1., component='structural'):
    if not ok:
        raise InfeasibleSolution(message,violations={} if deficit is None else {component:max(1e-12,deficit/max(scale,1e-12))})


def _close(a, b):
    return math.isclose(a, b, rel_tol=0., abs_tol=TOL)


def _vehicle_limits(inputs, v):
    veh = inputs['vehicles'][v]
    return float(veh['payload']), int(veh['n'])*int(veh['trips'])


def single_route_geometry(inputs):
    I,J,K=(sorted(inputs[x]) for x in ('suppliers','dcs','stores'))
    arcs=inputs['arcs']
    # Cache only route geometry (not fitness) during each scenario; every candidate is evaluated.
    geometry=inputs.get('_single_route_geometry')
    if geometry is None:
        geometry={}
        for stage,A,B in [('Direct',I,K),('Transit_Stage1',I,J),('Transit_Stage2',J,K)]:
            for a in A:
                for b in B:
                    route=[a,b,a] if stage=='Transit_Stage2' else [a,b]
                    if all(x in arcs for x in zip(route,route[1:])) and route_ok(inputs,stage,route):
                        geometry[stage,a,b]=route_metrics(inputs,stage,route)
        inputs['_single_route_geometry']=geometry
    return geometry


def _construct_mode(genes, inputs, *, scarcity_first):
    """Whole-store-first flow construction. Splits remain possible via middle keys,
    supplier/payload shortages and residual DC capacity. No fixed direct ratio.
    Scarce direct origins are reserved; only time/duty-compatible legs are considered.
    """
    g=_unpack(genes,inputs); I,J,K=(sorted(inputs[x]) for x in ('suppliers','dcs','stores'))
    ctrl,arcs=inputs['controls'],inputs['arcs'];ld_cap,ld_limit=_vehicle_limits(inputs,'LD');sd_cap,sd_limit=_vehicle_limits(inputs,'SD')
    demands={k:inputs['stores'][k]['demand'] for k in K};remaining={i:inputs['suppliers'][i]['cap'] for i in I}
    mandatory={j for j in J if inputs['dcs'][j]['is_mandatory']}
    candidates=sorted((j for j in g['facility'] if g['facility'][j]<=.5),key=lambda j:(g['facility'][j],j))
    selected=mandatory|set(candidates[:ctrl['max_new_dcs']]);dc_remaining={j:inputs['dcs'][j]['cap'] for j in selected}
    geometry=single_route_geometry(inputs)
    direct_options={k:[i for i in I if ('Direct',i,k) in geometry and remaining[i]>EPS] for k in K}
    eligible={k:[j for j in selected if ('Transit_Stage2',j,k) in geometry and any(('Transit_Stage1',i,j) in geometry and geometry['Transit_Stage1',i,j][2]+geometry['Transit_Stage2',j,k][2]<=ctrl['max_h']+TOL for i in I if remaining[i]>EPS)] for k in K}
    order=sorted(K,key=lambda k:(len(direct_options[k]),g['store_priority'][k],k))
    qjk=defaultdict(float);wij=defaultdict(float);zik=defaultdict(float);qijk=defaultdict(float);inbound_max=defaultdict(float);repair_log=[];trips=[]
    counts=Counter()
    def preferred(stage,dest):
        group={'Direct':'vehicle_direct','Transit_Stage1':'vehicle_inbound','Transit_Stage2':'vehicle_outbound'}[stage]
        return 'SD' if g[group][dest]<.5 else 'LD'
    def preferred_cap(stage,dest):
        v=preferred(stage,dest); other='LD' if v=='SD' else 'SD'
        if counts[v]>=_vehicle_limits(inputs,v)[1]:v=other
        return inputs['vehicles'][v]['payload']
    def add(stage,route,w,deliveries=()):
        dest=route[0] if stage=='Transit_Stage2' else route[-1]
        v=preferred(stage,dest); other='LD' if v=='SD' else 'SD'
        errors=[]
        for choice in (v,other):
            if choice not in ctrl['vehicle_compatibility'][stage] or w>inputs['vehicles'][choice]['payload']+Q_TOL or counts[choice]>=_vehicle_limits(inputs,choice)[1]:continue
            r=build_trip(inputs,stage=stage,vehicle_id=choice,route=route,flow_kg=w,store_deliveries=deliveries,trip_id=f'R{len(trips)+1:04d}')
            # When a class exceeds its available vehicles, test same-origin pairing, not just trip count.
            if counts[choice]+1>inputs['vehicles'][choice]['n']:
                try: assign_fleet(trips+[r],inputs,inbound_max)
                except InfeasibleSolution as exc:errors.append(exc);continue
            trips.append(r);counts[choice]+=1;return r
        if errors:raise errors[0]
        raise InfeasibleSolution('Flexible fleet: no compatible class with remaining dispatch capacity',violations={'fleet_dispatch_or_payload':1./max(1,ld_limit+sd_limit)})
    total_demand=sum(demands.values())
    sole={i:[k for k in K if direct_options[k]==[i]] for i in I}
    def residual(k):return max(0.,demands[k]-sum(qjk[j,k] for j in J))
    def reservations():return {i:sum(residual(k) for k in sole[i]) for i in I}
    def transit(k,request,avoid=None):
        if request<=EPS:return 0.
        for j in sorted(eligible[k],key=lambda j:(g['dc_preference'][j,k],arcs[j,k]['km'],j)):
            if not scarcity_first:
                qty=min(request,dc_remaining[j])
                if qty>EPS:qjk[j,k]+=qty;dc_remaining[j]-=qty;request-=qty
                if request<=EPS:break
                continue
            target=sum(qjk[j,a] for a in K)
            downstream=max([geometry['Transit_Stage2',j,k][2]]+[geometry['Transit_Stage2',j,a][2] for a in K if qjk[j,a]>EPS])
            opts=[i for i in I if i!=avoid and ('Transit_Stage1',i,j) in geometry and geometry['Transit_Stage1',i,j][2]+downstream<=ctrl['max_h']+TOL]
            res=reservations();avail=sum(max(0.,remaining[i]-res[i]) for i in opts)
            qty=min(request,dc_remaining[j],max(0.,avail-target))
            if qty>EPS:qjk[j,k]+=qty;dc_remaining[j]-=qty;request-=qty
            if request<=EPS:break
        return max(0.,request)
    if not scarcity_first:
        # Preserve V3 gene-driven requests, including fractional shipments.
        for k in order:
            x=g['direct_preference'][k]
            request=demands[k] if x<.40 or not direct_options[k] else ((1-x)*demands[k] if x<.50 else 0.)
            left=transit(k,request)
            if left>EPS:repair_log.append(f'{k}: transit request overflow {left:.3f} kg')
        for i in I:
            ks=sole[i];shortage=sum(residual(k) for k in ks)-remaining[i]
            if shortage>EPS:
                for k in sorted(ks,key=lambda k:(g['direct_preference'][k],g['store_priority'][k],k)):
                    if not eligible[k]:continue
                    before=residual(k);transit(k,before);shortage-=before-residual(k)
                    if shortage<=EPS:break
            _require_structure(shortage<=TOL,f'{i}: insufficient sole-origin capacity and eligible transit',deficit=shortage,scale=total_demand,component='sole_origin_shortage_kg')
    else:
        # Reserve DC capacity for stores with no direct source or a scarce sole origin.
        for k in order:
            if not direct_options[k]:
                left=transit(k,demands[k]);_require_structure(left<=TOL,f'{k}: no reachable supply',deficit=left,scale=total_demand,component='unallocated_kg')
        for i in I:
            ks=sole[i];shortage=sum(residual(k) for k in ks)-remaining[i]
            if shortage>EPS:
                for k in sorted(ks,key=lambda k:(g['direct_preference'][k],g['store_priority'][k],k)):
                    if not eligible[k]:continue
                    before=residual(k)
                    # A split-band key requests only the deficit; whole-store keys
                    # retain consolidation and avoid unnecessary extra dispatches.
                    request=min(before,shortage) if .40<=g['direct_preference'][k]<.50 else before
                    transit(k,request,avoid=i);moved=before-residual(k);shortage-=moved
                    if moved>EPS:repair_log.append(f'{k}: sole-origin relief {moved:.3f} kg')
                    if shortage<=EPS:break
            _require_structure(shortage<=TOL,f'{i}: insufficient sole-origin capacity and eligible transit',deficit=shortage,scale=total_demand,component='sole_origin_shortage_kg')
        # Optional requests use residual compatible upstream/DC capacity.
        for k in order:
            x=g['direct_preference'][k];desired=demands[k] if x<.40 else ((1-x)*demands[k] if x<.50 else 0.)
            request=max(0.,min(residual(k),desired-(demands[k]-residual(k))))
            left=transit(k,request)
            if left>EPS:repair_log.append(f'{k}: transit request reduced {left:.3f} kg')
    # B: inbound selection, preserving capacity needed by sole direct suppliers.
    reserved={i:sum(demands[k]-sum(qjk[j,k] for j in J) for k in K if direct_options[k]==[i]) for i in I}
    for j in sorted(selected,key=lambda j:(-sum(qjk[j,k] for k in K),j)):
        target=sum(qjk[j,k] for k in K);left=target
        downstream=max((geometry['Transit_Stage2',j,k][2] for k in K if qjk[j,k]>EPS),default=0.)
        while left>EPS:
            avail={i:max(0.,remaining[i]-reserved[i]) for i in I}
            options=[i for i in I if avail[i]>EPS and ('Transit_Stage1',i,j) in geometry and geometry['Transit_Stage1',i,j][2]+downstream<=ctrl['max_h']+TOL]
            _require_structure(bool(options),f'{j}: insufficient compatible inbound supply',deficit=left,scale=total_demand,component='inbound_shortage_kg')
            bias=.15+.80*g['supplier_distance_bias']['inbound']
            ranked=_near_rank(options,lambda i:arcs[i,j]['km'],lambda i:g['inbound_supplier'][j,i],bias)
            cap=preferred_cap('Transit_Stage1',j)
            fitting=[i for i in ranked if min(avail[i],cap)>=left-EPS];i=(fitting or ranked)[0];w=min(left,avail[i],cap)
            r=add('Transit_Stage1',[i,j],w);remaining[i]-=w;left-=w;wij[i,j]+=w;inbound_max[j]=max(inbound_max[j],r['outbound_h'])
        available={i:wij[i,j] for i in I}
        for k in order:
            left=qjk[j,k]
            for i in sorted(I,key=lambda i:(g['inbound_supplier'][j,i],i)):
                w=min(left,available[i]);
                if w>EPS:qijk[i,j,k]+=w;available[i]-=w;left-=w
                if left<=EPS:break
            _require_structure(left<=TOL,f'{j},{k}: cannot reconcile transit flow',deficit=left,scale=total_demand,component='flow_shortage_kg')
    # C: direct flows, prioritizing stores with few feasible suppliers. Nearby
    # suppliers are ranked by genes plus a preference to pair same-origin trips.
    direct_trips=defaultdict(list)
    for k in order:
        left=demands[k]-sum(qjk[j,k] for j in J)
        while left>EPS:
            options=[i for i in direct_options[k] if remaining[i]>EPS]
            _require_structure(bool(options),f'{k}: insufficient reachable direct supply',deficit=left,scale=total_demand,component='direct_shortage_kg')
            bias=.30+.65*g['supplier_distance_bias']['direct']
            ranked=_near_rank(options,lambda i:arcs[i,k]['km'],lambda i:g['direct_supplier'][k,i],bias)
            cap=preferred_cap('Direct',k)
            fitting=[i for i in ranked if min(remaining[i],cap)>=left-EPS];ranked=fitting or ranked
            # Fleet-aware tie preference without prohibiting alternative suppliers.
            def pair_penalty(i):
                _,dh,_,du=geometry['Direct',i,k]
                return 0 if any(r['driving_h']+dh<=ctrl['drive_cap']+TOL and r['cycle_duty_h']+du+ctrl['rest_allowance']<=ctrl['duty_cap']+TOL for r in direct_trips[i]) else 1
            i=min(ranked,key=lambda i:ranked.index(i)+(.9+2*g['supplier_distance_bias']['direct'])*pair_penalty(i))
            w=min(left,remaining[i],cap);r=add('Direct',[i,k],w,[{'store_id':k,'qty_kg':w}]);direct_trips[i].append(r)
            remaining[i]-=w;left-=w;zik[i,k]+=w
    # Recompute batch readiness after assigning supplier trips, including inbound waiting.
    if ctrl['strict_clock']:
        ss,_=assign_fleet(trips,inputs,inbound_max);start={r['trip_id']:r['relative_start_h'] for r in ss}
        for r in trips:
            if r['stage']=='Transit_Stage1':inbound_max[r['dc_id']]=max(inbound_max[r['dc_id']],start[r['trip_id']]+r['outbound_h'])
    # D: multi-stop DC delivery; every added stop must permit a real return and
    # full upstream + outbound time. Route splitting remains a free decision.
    for j in sorted(selected):
        pending={k:qjk[j,k] for k in K if qjk[j,k]>EPS}
        while pending:
            route=[j];drops=[];load=0.;cap=preferred_cap('Transit_Stage2',j)
            while cap-load>EPS:
                a=route[-1]
                options=[]
                for k in pending:
                    if k in route or (a,k) not in arcs or (k,j) not in arcs:continue
                    trial=route+[k,j]
                    if route_ok(inputs,'Transit_Stage2',trial) and inbound_max[j]+route_metrics(inputs,'Transit_Stage2',trial)[2]<=ctrl['max_h']+TOL:options.append(k)
                if not options:break
                k=_near_rank(options,lambda k:arcs[a,k]['km'],lambda k:g['stop_priority'][j,k],g['route_distance_bias'][j])[0]
                w=min(pending[k],cap-load);route.append(k);drops.append({'store_id':k,'qty_kg':w});load+=w;pending[k]-=w
                if pending[k]<=EPS:del pending[k]
                if g['route_split'][j,k]>.90:break
            _require_structure(bool(drops),f'{j}: no feasible outbound route',deficit=sum(pending.values()),scale=total_demand,component='outbound_shortage_kg');add('Transit_Stage2',route+[j],load,drops)
    assign_fleet(trips,inputs,inbound_max)
    active=mandatory|{j for j in J if sum(qjk[j,k] for k in K)>EPS}
    return {'genes':_normalize_genes(genes,inputs),'trips':trips,'active_dcs':sorted(active),'z':{k:v for k,v in zik.items() if v>EPS},'q':{k:v for k,v in qijk.items() if v>EPS},'w':{k:v for k,v in wij.items() if v>EPS},'q_jk':{k:v for k,v in qjk.items() if v>EPS},'repair_log':repair_log}


# 3. Reconcile all mathematical flow decisions against decoded dispatches.

def _validate_structure(plan, inputs):
    z,q,w,qjk=map(lambda key:plan[key],('z','q','w','q_jk'))
    I,J,K=(sorted(inputs[s]) for s in ('suppliers','dcs','stores'))
    def get(d,*key): return d.get(key,0.)
    mandatory={j for j in J if inputs['dcs'][j]['is_mandatory']}
    active=set(plan['active_dcs'])
    _require_structure(mandatory<=active and active<=set(J) and len(active-mandatory)<=inputs['controls']['max_new_dcs'], 'Facility policy violation')
    for d,domains in [(z,(I,K)),(q,(I,J,K)),(w,(I,J)),(qjk,(J,K))]:
        _require_structure(all(len(key)==len(domains) and all(a in dom for a,dom in zip(key,domains))
                     and math.isfinite(v) and v>0 for key,v in d.items()),'Invalid flow index or domain')
    direct=defaultdict(float); inbound=defaultdict(float); outbound=defaultdict(float); count=Counter()
    for r in plan['trips']:
        count[r['vehicle_id']]+=1
        # Rebuild metrics to validate route/vehicle/payload via M1's canonical builder.
        canonical=build_trip(inputs,stage=r['stage'],vehicle_id=r['vehicle_id'],route=r['route'],
                             flow_kg=r['flow_kg'],store_deliveries=r['store_deliveries'],trip_id=r['trip_id'])
        _require_structure(all(_close(r[k],canonical[k]) for k in ('roundtrip_km','outbound_h','cooling_h')), 'Trip metric mismatch')
        if r['stage']=='Direct': direct[r['from_id'],r['to_id']]+=r['flow_kg']
        elif r['stage']=='Transit_Stage1': inbound[r['from_id'],r['dc_id']]+=r['flow_kg']
        else:
            for d in r['store_deliveries']: outbound[r['dc_id'],d['store_id']]+=d['qty_kg']
    ids=[r['trip_id'] for r in plan['trips']]
    _require_structure(len(ids)==len(set(ids)),'Duplicate trip ID')
    for k in K:
        _require_structure(_close(sum(get(z,i,k) for i in I)+sum(get(q,i,j,k) for i in I for j in J),inputs['stores'][k]['demand']),f'{k}: demand imbalance')
    for i in I:
        _require_structure(sum(get(z,i,k) for k in K)+sum(get(q,i,j,k) for j in J for k in K)<=inputs['suppliers'][i]['cap']+TOL,f'{i}: supplier capacity')
        for k in K: _require_structure(_close(get(z,i,k),direct[i,k]),f'{i},{k}: direct flow mismatch')
        for j in J:
            _require_structure(_close(sum(get(q,i,j,k) for k in K),get(w,i,j)) and _close(get(w,i,j),inbound[i,j]),f'{i},{j}: inbound flow mismatch')
    for j in J:
        throughput=sum(get(qjk,j,k) for k in K)
        _require_structure(throughput<=inputs['dcs'][j]['cap']*(j in active)+TOL and (j in mandatory or j not in active or throughput>EPS),f'{j}: facility capacity/activation')
        for k in K:
            _require_structure(_close(sum(get(q,i,j,k) for i in I),get(qjk,j,k)) and _close(get(qjk,j,k),outbound[j,k]),f'{j},{k}: outbound flow mismatch')
    for v in count: _require_structure(count[v]<=_vehicle_limits(inputs,v)[1],f'{v}: dispatch capacity')


def _construct(genes, inputs):
    """Deterministic primary construction, with one structural repair retry.

    No objective evaluation or stored chromosome is used to choose a mode.
    A complete primary plan is preserved even when its objective caps fail later.
    If both modes fail, keep the lower observed normalized violation (not a full CV).
    """
    errors=[]
    for mode in (False, True):
        try:
            plan=_construct_mode(genes,inputs,scarcity_first=mode)
            _validate_structure(plan,inputs)
            plan['decoder_mode']='scarcity_fallback' if mode else 'gene_first'
            return plan
        except InfeasibleSolution as exc:
            errors.append(exc)
    best=min(errors,key=lambda e:sum(e.violations.values()) if e.violations else inf)
    best.decoder_fallback_failed=True
    raise best


def _decision_records(plan, inputs):
    """JSON-friendly sparse decision records; omitted flow/arc entries equal zero."""
    route_arcs=[]; visit_order=[]; deliveries=[]
    for r in plan['trips']:
        rid=r['trip_id']; load=r['flow_kg']; drops={d['store_id']:d['qty_kg'] for d in r['store_deliveries']}
        for a,b in zip(r['route'],r['route'][1:]):
            route_arcs.append({'r':rid,'a':a,'b':b,'x_rab':1,'L_rab':load})
            load-=drops.get(b,0.)
            if abs(load)<TOL: load=0.
        for pos,d in enumerate(r['store_deliveries'],1):
            deliveries.append({'r':rid,'k':d['store_id'],'g_rk':d['qty_kg']})
            if r['stage']=='Transit_Stage2': visit_order.append({'r':rid,'k':d['store_id'],'u_rk':pos})
    return {'y_j':{j:int(j in plan['active_dcs']) for j in sorted(inputs['dcs'])},
            'z_ik':[{'i':i,'k':k,'kg':v} for (i,k),v in sorted(plan['z'].items())],
            'q_ijk':[{'i':i,'j':j,'k':k,'kg':v} for (i,j,k),v in sorted(plan['q'].items())],
            'w_ij':[{'i':i,'j':j,'kg':v} for (i,j),v in sorted(plan['w'].items())],
            'q_jk':[{'j':j,'k':k,'kg':v} for (j,k),v in sorted(plan['q_jk'].items())],
            'route_arcs':route_arcs,'visit_order':visit_order,'deliveries':deliveries}


# 4. Public M2 interface

def decode_plan(genes, inputs, rng=None):
    """Return complete repaired plan; deterministic for given genes and inputs.

    Structural constraints are checked; objective caps are checked by M1 during
    evaluation (or by check_constraints). The decoder does not evaluate C/E/T.
    """
    plan=_construct(genes,inputs)
    decisions=_decision_records(plan,inputs)
    return {'genes':plan['genes'],'trips':plan['trips'],'active_dcs':plan['active_dcs'],
            'decisions':decisions,'repair_log':plan['repair_log'],'decoder_mode':plan['decoder_mode']}


class DecodedTrips(list):
    """List compatible with M1; records actual flow adjustments for diagnostics."""
    def __init__(self, trips, repair_log, decoder_mode):
        super().__init__(trips)
        self.repair_log=tuple(repair_log)
        self.decoder_mode=decoder_mode


def decode(genes, inputs, rng=None):
    """M3 adapter: return M1-format complete dispatches or raise InfeasibleSolution."""
    plan=_construct(genes,inputs)
    return DecodedTrips(plan['trips'],plan['repair_log'],plan['decoder_mode'])


def check_constraints(genes, inputs):
    """Standalone full check, including M1 time/CO2 caps; NOT called by M3 decode."""
    try:
        plan=decode_plan(genes,inputs)
        details=evaluate_details(plan['trips'],inputs,enforce_caps=False)
        return {'feasible':details['feasible'],'violations':details['violations'],
                'objectives':details['objectives'],'plan':plan,'details':details}
    except InfeasibleSolution as exc:
        return {'feasible':False,'violations':{'structural':str(exc)},'objectives':None,'plan':None}


# 5. Callback compatibility for chromosome-based optimizers.

def repair_fn(chromosome, inputs):
    """Normalize keys; deterministic constructive flow repair occurs in decode_fn.

    Flags certify the structural decoded plan, not objective caps. An unrepairable
    plan raises InfeasibleSolution rather than supplying empty legs or fake fitness.
    """
    genes=_normalize_genes(chromosome,inputs)
    decode(genes,inputs)
    return genes, {'structural_feasible':True}


def flags_fn(flags):
    return flags.get('structural_feasible') is True


def decode_fn(chromosome, inputs):
    return decode(chromosome,inputs)


# ============================================================================
# M3 — NSGA-II, SA-NSGA-II and LHS-SA-NSGA-II
# ============================================================================

# ========================================================================
# NSGA-II operators
# ========================================================================

@dataclass
class Individual:
    genes: tuple
    objectives: tuple | None = None
    legs: object = None
    rank: int = 0
    crowding: float = 0.0
    violation: float = 0.0
    complete_objectives: bool = False
    @property
    def violation_key(self):
        # Full objective-cap violations before incomplete plans; partial measured deficits only.
        return (0 if self.complete_objectives else 1,self.violation)

    @property
    def feasible(self):
        return self.objectives is not None


def dominates(a, b):
    if a.feasible != b.feasible:
        return a.feasible
    if not a.feasible:
        return a.violation_key < b.violation_key
    return all(x <= y for x,y in zip(a.objectives,b.objectives)) and any(x < y for x,y in zip(a.objectives,b.objectives))


def fronts(pop):
    n=len(pop); defeated=[[] for _ in pop]; count=[0]*n
    for i in range(n):
        for j in range(i+1,n):
            if dominates(pop[i],pop[j]):
                defeated[i].append(j); count[j]+=1
            elif dominates(pop[j],pop[i]):
                defeated[j].append(i); count[i]+=1
    ids=[i for i,c in enumerate(count) if c==0]; result=[]
    while ids:
        next_ids=[]; front=[]
        for i in ids:
            pop[i].rank=len(result); front.append(pop[i])
            for j in defeated[i]:
                count[j]-=1
                if count[j]==0: next_ids.append(j)
        result.append(front); ids=next_ids
    return result


def crowding(front):
    for p in front: p.crowding=0.0
    if not front or not front[0].feasible: return
    for i in range(len(front[0].objectives)):
        order=sorted(front,key=lambda p:p.objectives[i]); lo=order[0].objectives[i]; hi=order[-1].objectives[i]
        if hi==lo: continue
        order[0].crowding=order[-1].crowding=inf
        for k in range(1,len(order)-1):
            order[k].crowding+=(order[k+1].objectives[i]-order[k-1].objectives[i])/(hi-lo)


def select(pop, n, rng):
    result=[]
    for front in fronts(pop):
        crowding(front)
        if len(result)+len(front)<=n: result.extend(front)
        else:
            rng.shuffle(front)  # reproducible tie-breaking
            result.extend(sorted(front,key=lambda x:x.crowding,reverse=True)[:n-len(result)])
            break
    return result


def tournament(pop,rng):
    a,b=rng.sample(pop,2); ka=(a.rank,-a.crowding); kb=(b.rank,-b.crowding)
    return a if ka<kb else b if kb<ka else rng.choice((a,b))


def macro_mutation(genes, inputs, rng, *, use_geometry=True):
    """Common strategic gene move, used by all algorithms (not additional scoring).
    Random supplier rank swaps, facility toggles, and allocation switches can
    move strongly ranked keys without hundreds of small Gaussian perturbations.
    """
    g=list(genes);sp=gene_spans(inputs);I,J,K=(sorted(inputs[x]) for x in ('suppliers','dcs','stores'))
    move=rng.choice(('supplier','supplier','allocation','allocation','facility','dc','routing','bias','vehicle','vehicle'))
    if move=='supplier':
        group=rng.choice(('direct_supplier','direct_supplier','inbound_supplier'))
        dest=rng.choice(K if group=='direct_supplier' else J)
        stage='Direct' if group=='direct_supplier' else 'Transit_Stage1'
        geo=inputs.get('_single_route_geometry',{}) if use_geometry else {}
        opts=[i for i in I if (stage,i,dest) in geo] if geo else I
        if len(opts)>1:
            indices=[sp[group][dest,i] for i in opts];a=min(indices,key=lambda x:g[x]);b=rng.choice([x for x in indices if x!=a]);g[a],g[b]=g[b],g[a]
            if g[a]==g[b]:g[b]=rng.uniform(0,.15);g[a]=rng.uniform(.85,1)
    elif move=='allocation':
        for k in rng.sample(K,min(len(K),rng.choice((1,1,2)))):g[sp['direct_preference'][k]]=rng.choice((0.,.45,1.))
    elif move=='facility' and sp['facility']:
        j=rng.choice(list(sp['facility']));a=sp['facility'][j];g[a]=.95 if g[a]<=.5 else .05
    elif move=='dc':
        k=rng.choice(K);indices=[sp['dc_preference'][j,k] for j in J];a=min(indices,key=lambda x:g[x]);b=rng.choice(indices);g[a],g[b]=g[b],g[a]
        if a==b:g[b]=rng.random()
    elif move=='vehicle':
        group=rng.choice(('vehicle_direct','vehicle_inbound','vehicle_outbound'));a=rng.choice(list(sp[group].values()));g[a]=1.-g[a]
    elif move=='routing':
        j,k=rng.choice(J),rng.choice(K);a=sp['route_split'][j,k];g[a]=.99 if g[a]<=.90 else .1;g[sp['stop_priority'][j,k]]=rng.random()
    else:
        a=rng.choice([*sp['supplier_distance_bias'].values(),*sp['route_distance_bias'].values()]);g[a]=rng.random()
    return tuple(g)


def offspring(a,b,rng,pc,pm,step,inputs=None,macro_probability=.2):
    genes=list(a.genes)
    if rng.random()<pc:
        genes=[x if rng.random()<.5 else y for x,y in zip(a.genes,b.genes)]
    for i,x in enumerate(genes):
        if rng.random()<pm:
            genes[i]=rng.random() if rng.random()<.2 else min(1.,max(0.,x+rng.gauss(0.,step)))
    if inputs is not None and rng.random()<macro_probability:return macro_mutation(genes,inputs,rng)
    return tuple(genes)

# ========================================================================
# Latin hypercube initialization
# ========================================================================

def geometry_guided_genes(inputs,n,seed):
    """Independent shared initialization. No workbook reference or objective calls."""
    rng=random.Random(seed+17011);sp=gene_spans(inputs);geo=single_route_geometry(inputs)
    I,J,K=(sorted(inputs[x]) for x in ('suppliers','dcs','stores'));c=inputs['controls']
    candidates=list(sp['facility']);rng.shuffle(candidates)
    configs=[()]+[(j,) for j in candidates] if c['max_new_dcs'] else [()]
    if c['max_new_dcs']>=2:configs += [(a,b) for idx,a in enumerate(candidates) for b in candidates[idx+1:]]
    genomes=[]
    for z in range(n):
        g=[rng.random() for _ in range(dimension(inputs))];chosen=configs[z%len(configs)];style=z%4
        for j,a in sp['facility'].items():g[a]=rng.uniform(0,.2) if j in chosen else rng.uniform(.8,1.)
        for k,a in sp['direct_preference'].items():g[a]=rng.uniform(.55,1.) if style!=3 or rng.random()<.75 else rng.uniform(0,.4)
        for group,stage,dests in [('direct_supplier','Direct',K),('inbound_supplier','Transit_Stage1',J)]:
            for dest in dests:
                opts=[i for i in I if (stage,i,dest) in geo]
                if style==0:key=lambda i:geo[stage,i,dest][0]
                elif style==1:key=lambda i:geo[stage,i,dest][2]
                elif style==2:key=lambda i:-inputs['suppliers'][i]['cap']
                else:key=lambda i:geo[stage,i,dest][3]
                opts=sorted(opts,key=key)
                for rank,i in enumerate(opts):g[sp[group][dest,i]]=(rank+rng.random()*.6)/max(1,len(opts))
        for a in sp['supplier_distance_bias'].values():g[a]=rng.uniform(.05,.5) if style==2 else rng.uniform(.65,1.)
        # Shared guided subset favors lower-cost SD but includes LD exploration.
        for group in ('vehicle_direct','vehicle_inbound','vehicle_outbound'):
            for a in sp[group].values():g[a]=rng.uniform(0,.49) if rng.random()<.85 else rng.uniform(.51,1.)
        genomes.append(tuple(g))
    return genomes


def initialize(n, dimension, rng, lhs_fraction=0.0, lhs_columns=None):
    m=round(n*lhs_fraction)
    samples=[[rng.random() for _ in range(dimension)] for _ in range(n)]
    cols=range(dimension) if lhs_columns is None else lhs_columns
    for j in cols:
        strata=list(range(m)); rng.shuffle(strata)
        for i,k in enumerate(strata): samples[i][j]=(k+rng.random())/m
    rng.shuffle(samples)
    return [tuple(x) for x in samples]

# ========================================================================
# Simulated annealing
# ========================================================================

def energy(individual, scales, weights):
    return sum(w*x/s for x,s,w in zip(individual.objectives,scales,weights))


def accept(current,candidate,temp,scales,weights,rng):
    if not candidate.feasible:
        if current.feasible:return False
        if candidate.violation_key[0]!=current.violation_key[0]:return candidate.violation_key[0]<current.violation_key[0]
        if candidate.violation==current.violation:return True
        delta=candidate.violation-current.violation
        return delta<=0 or rng.random()<math.exp(-delta/temp)
    if not current.feasible or dominates(candidate,current): return True
    delta=energy(candidate,scales,weights)-energy(current,scales,weights)
    return delta<=0 or rng.random()<math.exp(-delta/temp)


def default_neighbor(genes,rng,step):
    out=list(genes); j=rng.randrange(len(out)); out[j]=min(1.,max(0.,out[j]+rng.gauss(0.,step)))
    return tuple(out)

# ========================================================================
# Optimization engine
# ========================================================================

ALGORITHMS=('NSGA-II','SA-NSGA-II','LHS-SA-NSGA-II')

class RejectedCandidate(ValueError):
    """M2 may raise this for an unrepairable chromosome."""

@dataclass(frozen=True)
class Config:
    population: int=50
    budget: int=10000
    crossover: float=.7
    mutation: float=.05
    mutation_step: float=.15
    lhs_fraction: float=.3  # initial population sampling, NOT direct share
    lhs_mode: str="selective"
    sa_trials: int=2
    sa_probability: float=.25  # fraction of offspring receiving local search in expectation
    initial_temperature: float=.03
    final_temperature: float=.001
    cooling_rate: float=.95
    sa_step: float=.15
    max_generations: int | None=None
    macro_probability: float=.20
    guided_fraction: float=.40

    def validate(self):
        if self.population<2 or self.budget<self.population or self.sa_trials<1:
            raise ValueError('Invalid population, budget or SA trials')
        if any(not 0<=x<=1 for x in (self.crossover,self.mutation,self.lhs_fraction,self.sa_probability,self.macro_probability,self.guided_fraction)):
            raise ValueError('Probabilities must be in [0,1]')
        if self.guided_fraction>=1:raise ValueError('Guided fraction must be below 1')
        if self.lhs_mode not in ('selective','full'):
            raise ValueError('lhs_mode must be selective or full')
        if not 0<self.final_temperature<=self.initial_temperature or not 0<self.cooling_rate<=1:
            raise ValueError('Invalid temperature schedule')
        if self.mutation_step<=0 or self.sa_step<=0 or (self.max_generations is not None and self.max_generations<1):
            raise ValueError('Invalid search step or generation limit')


def optimize(inputs, seed, config, *, algorithm, dimension, decode, evaluator, infeasible_errors=(), scales, neighbor=None):
    """decode(genes, inputs, rng) -> repaired legs, or raise RejectedCandidate.
    evaluator(legs,inputs) -> (C,E,T), or raise declared infeasible exception.
    Budget counts candidate scoring attempts, including failed decoding and SA trials.
    Actual evaluator calls are logged separately; no invalid candidate enters archive.
    """
    config.validate()
    if algorithm not in ALGORITHMS or not isinstance(dimension,int) or dimension<1: raise ValueError('Invalid algorithm or dimension')
    if len(scales)!=3 or not all(math.isfinite(s) and s>0 for s in scales): raise ValueError('Provide 3 common positive SA scales')
    rng=random.Random(seed); start=time.perf_counter(); attempts=calls=feasible_count=0; generation=0
    archive=[]; history=[]; failures=Counter(); errors=(RejectedCandidate,)+tuple(infeasible_errors)
    use_sa=algorithm in ('SA-NSGA-II','LHS-SA-NSGA-II')
    use_lhs=algorithm == 'LHS-SA-NSGA-II'
    sa_counts=Counter({k:0 for k in ('trials','accepted','unchanged_objectives','improved_energy','dominates_current','infeasible','uphill_accepted','cv_improved','first_feasible_transition')})
    fs=gene_spans(inputs)['facility'];unique_objectives=set();unique_genomes=set();unique_routes=set()
    dc_configs=Counter();facility_attempts=Counter();failure_components=Counter()
    first_feasible=None;best_partial=None;best_complete=None;repair_counts=Counter()
    last_report=0

    def score(genes):
        nonlocal attempts,calls,feasible_count,archive,first_feasible,best_partial,best_complete
        if attempts>=config.budget: raise RuntimeError('Budget exhausted')
        genes=tuple(genes)
        if len(genes)!=dimension or any(not math.isfinite(x) or not 0<=x<=1 for x in genes): raise ValueError('Adapter produced invalid genome')
        attempts+=1
        unique_genomes.add(hashlib.blake2b(np.asarray(genes,dtype="<f8").tobytes(),digest_size=16).digest())
        chosen=sorted((j for j,a in fs.items() if genes[a]<=.5),key=lambda j:(genes[fs[j]],j))[:inputs['controls']['max_new_dcs']]
        facility_attempts[';'.join(sorted(chosen)) or 'none']+=1
        try:
            legs=decode(genes,inputs,rng)
            mode=getattr(legs,'decoder_mode','unknown')
            repair_counts['decoded_'+mode]+=1
            adjusted=bool(getattr(legs,'repair_log',()))
            if adjusted:repair_counts['decoded_with_adjustments']+=1
            calls+=1
            raw=tuple(float(x) for x in evaluator(legs,inputs))
            if len(raw)!=3 or any(not math.isfinite(x) or x<0 for x in raw): raise ValueError('Invalid objective tuple; inspect evaluator')
        except errors as e:
            failures[str(e).split(':')[0]]+=1
            if getattr(e,'decoder_fallback_failed',False):repair_counts['both_modes_failed']+=1
            components=getattr(e,'violations',{}) or {};cv=sum(components.values()) if components else inf
            complete=getattr(e,'objectives',None) is not None
            failure_components.update(list(components) or ['unquantified'])
            if math.isfinite(cv):
                if complete:best_complete=cv if best_complete is None else min(best_complete,cv)
                else:best_partial=cv if best_partial is None else min(best_partial,cv)
            return Individual(genes,violation=cv,complete_objectives=complete)
        feasible_count+=1
        if adjusted:repair_counts['feasible_with_adjustments']+=1
        repair_counts['feasible_'+mode]+=1
        if first_feasible is None:first_feasible=attempts
        unique_routes.add(tuple(sorted((r['stage'],r['vehicle_id'],tuple(r['route'])) for r in legs)))
        dc_configs[';'.join(sorted({r['dc_id'] for r in legs if r['dc_id']}|{j for j,d in inputs['dcs'].items() if d['is_mandatory']}))]+=1
        unique_objectives.add(raw)
        p=Individual(genes,raw,legs)
        if not any(q.objectives==raw or dominates(q,p) for q in archive):
            archive=[q for q in archive if not dominates(p,q)]; archive.append(p)
        return p

    def log():
        nonlocal last_report
        if attempts-last_report>=1000 and attempts<config.budget:
            print(f"  {algorithm} seed={seed}: {attempts}/{config.budget} attempts; feasible={feasible_count}; Pareto={len(archive)}",flush=True)
            last_report=attempts
        history.append({'generation':generation,'evals':attempts,'objective_calls':calls,'feasible_evals':feasible_count,
                        'feasible_population':sum(p.feasible for p in pop),'pareto_size':len(archive),
                        'sa_evals':sa_counts['trials'],'unique_objectives':len(unique_objectives),
                        'unique_chromosomes':len(unique_genomes),'unique_route_structures':len(unique_routes),
                        'first_feasible_evaluation':first_feasible,'best_partial_violation':best_partial,'best_complete_violation':best_complete,
                        'min_C':min((p.objectives[0] for p in archive),default=None),
                        'min_E':min((p.objectives[1] for p in archive),default=None),
                        'min_T':min((p.objectives[2] for p in archive),default=None),
                        'runtime_s':time.perf_counter()-start})

    frac=config.lhs_fraction if use_lhs else 0.0
    cols=strategic_lhs_columns(inputs) if use_lhs and config.lhs_mode=='selective' else None
    # Same independent geometry-guided subset for all three algorithms.
    ng=min(config.population-1,round(config.population*config.guided_fraction))
    guided=geometry_guided_genes(inputs,ng,seed)
    nr=config.population-len(guided);nl=min(nr,round(config.population*frac))
    initial=guided+initialize(nr,dimension,rng,nl/nr,cols)
    pop=select([score(g) for g in initial],config.population,rng)
    initial_feasible=feasible_count; initial_unique=len(unique_objectives); log()
    while attempts<config.budget and (config.max_generations is None or generation<config.max_generations):
        kids=[]
        while len(kids)<config.population and attempts<config.budget:
            a,b=tournament(pop,rng),tournament(pop,rng)
            p=score(offspring(a,b,rng,config.crossover,config.mutation,config.mutation_step,inputs,config.macro_probability))
            if use_sa and rng.random()<config.sa_probability:
                weights=[rng.expovariate(1.) for _ in range(3)]
                total=sum(weights); weights=[w/total for w in weights]
                temp=max(config.final_temperature,config.initial_temperature*config.cooling_rate**generation)
                for _ in range(config.sa_trials):
                    if attempts>=config.budget: break
                    genes=(neighbor(p.genes,inputs,rng,config.sa_step,p.legs) if neighbor else default_neighbor(p.genes,rng,config.sa_step))
                    q=score(genes); sa_counts['trials']+=1
                    if not q.feasible: sa_counts['infeasible']+=1
                    if not p.feasible and q.feasible:sa_counts['first_feasible_transition']+=1
                    if not p.feasible and not q.feasible and q.violation_key<p.violation_key:sa_counts['cv_improved']+=1
                    if q.feasible and p.feasible:
                        if all(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-8) for a,b in zip(p.objectives,q.objectives)):
                            sa_counts['unchanged_objectives']+=1
                        if energy(q,scales,weights)<energy(p,scales,weights): sa_counts['improved_energy']+=1
                        if dominates(q,p): sa_counts['dominates_current']+=1
                    if accept(p,q,temp,scales,weights,rng):
                        if p.feasible and q.feasible and energy(q,scales,weights)>energy(p,scales,weights):
                            sa_counts['uphill_accepted']+=1
                        p=q; sa_counts['accepted']+=1
                    temp=max(config.final_temperature,temp*config.cooling_rate)

            kids.append(p)
        pop=select(pop+kids,config.population,rng); generation+=1; log()
    archive.sort(key=lambda p:p.objectives)
    return {'algorithm':algorithm,'seed':seed,'config':asdict(config),'scales':list(scales),'evals':attempts,'objective_calls':calls,
            'feasible_evals':feasible_count,'runtime_s':time.perf_counter()-start,'generations':generation,
            'failures':dict(failures),'history':history,'pareto':archive,
            'initial_feasible':initial_feasible,'initial_unique_objectives':initial_unique,'initial_lhs_count':nl,
            'unique_objectives':len(unique_objectives),'sa_diagnostics':dict(sa_counts),
            'initial_guided_count':len(guided),'success':bool(archive),'first_feasible_evaluation':first_feasible,
            'unique_chromosomes':len(unique_genomes),'unique_route_structures':len(unique_routes),
            'facility_attempt_counts':dict(facility_attempts),'feasible_dc_config_counts':dict(dc_configs),
            'failure_components':dict(failure_components),'best_partial_violation':best_partial,'best_complete_violation':best_complete,
            'repair_diagnostics':{k:repair_counts[k] for k in ('decoded_with_adjustments','feasible_with_adjustments','decoded_gene_first','decoded_scarcity_fallback','both_modes_failed','feasible_gene_first','feasible_scarcity_fallback')},
            'stop_reason':'budget' if attempts==config.budget else 'generation_limit'}

# ========================================================================
# Experiment runner
# ========================================================================

def csv_file(path, rows, fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)


# ============================================================================
# M4 — Integrated experiments, metrics, sensitivity and reporting
# ============================================================================

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def nondominated(points):
    """Unique minimization points, independent of algorithm or run order."""
    front = []
    for p in sorted(set(tuple(float(x) for x in p) for p in points)):
        # Earlier points have first objective <= p; a later point cannot dominate p.
        if not any(all(a <= b for a, b in zip(q, p)) for q in front):
            front.append(p)
    return front


def area_2d(points, ref):
    """Union area of rectangles [y, ref_y] x [z, ref_z]."""
    best_z = ref[1]
    area = 0.0
    for y, z in sorted(points):
        if z < best_z:
            area += (ref[0] - y) * (best_z - z)
            best_z = z
    return area


def hypervolume_3d(points, ref=(1.1, 1.1, 1.1)):
    """Exact dominated volume for three minimization objectives by x-sweep."""
    pts = nondominated(points)
    if any(len(p) != 3 or any(not math.isfinite(x) or x > r for x, r in zip(p, ref)) for p in pts):
        raise ValueError('Hypervolume point lies outside reference bounds')
    if not pts:
        return 0.0
    volume = 0.0
    active = []
    for i, (x, y, z) in enumerate(pts):
        active.append((y, z))
        next_x = pts[i + 1][0] if i + 1 < len(pts) else ref[0]
        volume += (next_x - x) * area_2d(active, ref[1:])
    return volume


def igd(reference, approximation):
    """Mean Euclidean distance from pooled reference points to approximation."""
    if not reference or not approximation:
        return None
    a = np.asarray(approximation, dtype=float)
    r = np.asarray(reference, dtype=float)
    return float(np.concatenate([np.sqrt(((r[i:i+128, None, :] - a[None, :, :])**2).sum(axis=2)).min(axis=1)
                                 for i in range(0, len(r), 128)]).mean())


def spacing(points):
    """Schott-style spacing: sample SD of nearest Manhattan distances."""
    if len(points) < 2:
        return None
    a = np.asarray(points, dtype=float)
    nearest = []
    for i in range(0, len(a), 128):
        d = np.abs(a[i:i+128, None, :] - a[None, :, :]).sum(axis=2)
        d[np.arange(len(d)), np.arange(i, i+len(d))] = np.inf
        nearest.extend(d.min(axis=1).tolist())
    return statistics.stdev(nearest)



def generalized_spread(reference, approximation):
    """Generalized spread: reference extremes + nearest-neighbor Euclidean distances.

    One extreme per objective; ties resolved lexicographically. Lower is better.
    Undefined for fewer than two distinct approximation points or zero denominator.
    """
    if not reference or len(approximation) < 2:
        return None
    a = np.asarray(approximation, dtype=float)
    extremes = [min(reference, key=lambda p: (p[i], p)) for i in range(3)]
    e = sum(float(np.linalg.norm(a - np.asarray(p), axis=1).min()) for p in extremes)
    near = []
    for i in range(0, len(a), 128):
        d = np.sqrt(((a[i:i+128, None, :] - a[None, :, :])**2).sum(axis=2))
        d[np.arange(len(d)), np.arange(i, i+len(d))] = np.inf
        near.extend(d.min(axis=1).tolist())
    mean = statistics.mean(near)
    denom = e + len(near) * mean
    return (e + sum(abs(v-mean) for v in near)) / denom if denom > 0 else None


def scenario_inputs(base,factor,multiplier):
    data=copy.deepcopy(base);data.pop('_single_route_geometry',None);c=data['controls']
    if factor=='demand':
        for d in data['stores'].values():d['demand']*=multiplier
    elif factor=='demand_blend':
        for d in data['stores'].values():d['demand']=(1-multiplier)*d['legacy_demand']+multiplier*d['weighted_demand']
    elif factor=='supply_ratio':
        r=multiplier*sum(d['demand'] for d in data['stores'].values())/sum(d['cap'] for d in data['suppliers'].values())
        for d in data['suppliers'].values():d['cap']*=r
    elif factor=='rent':
        for d in data['dcs'].values():
            if not d['is_mandatory']:d['rent']*=multiplier
    elif factor=='legacy_rent':
        for d in data['dcs'].values():
            if not d['is_mandatory']:d['rent']=d['legacy_rent']
    elif factor in ('diesel','electricity'):c['diesel_price' if factor=='diesel' else 'elec_price']*=multiplier
    elif factor in ('max_new_dcs','co2_cap','delivery_limit','alpha','product_value'):
        c[{'delivery_limit':'max_h','product_value':'price_M'}.get(factor,factor)]=int(multiplier) if factor=='max_new_dcs' else multiplier
    elif factor!='none':raise ValueError(f'Unknown scenario {factor}')
    return data


def make_plots(out, points, history, metrics, algorithms=ALGORITHMS):
    """Publication-ready PNGs; convergence is archive-wise best per objective."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {'C': 'Cost (million VND/day)', 'E': 'CO₂ (kg/day)', 'T': 'Maximum delivery time (h)'}
    for x, y in [('C','E'), ('C','T'), ('E','T')]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for alg in algorithms:
            p = [r for r in points if r['algorithm'] == alg]
            if p:
                ax.scatter([r[x]/1e6 if x=='C' else r[x] for r in p],
                           [r[y]/1e6 if y=='C' else r[y] for r in p], s=16, alpha=.65, label=alg)
        ax.set(xlabel=labels[x], ylabel=labels[y], title='Feasible per-run Pareto archives')
        if ax.has_data(): ax.legend(fontsize=8)
        ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/f'pareto_{x}_{y}.png', dpi=180); plt.close(fig)
    for key in ('C','E','T'):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for alg in algorithms:
            rr = [r for r in history if r['algorithm']==alg]
            seed_ids = sorted(set(r['seed'] for r in rr))
            labelled = False
            for seed in seed_ids:
                rows = [r for r in rr if r['seed']==seed and r[f'min_{key}'] is not None]
                if rows:
                    ax.plot([r['evals'] for r in rows], [r[f'min_{key}']/(1e6 if key=='C' else 1) for r in rows],
                            color=f'C{algorithms.index(alg)}', alpha=.45, label=None if labelled else alg)
                    labelled = True
        ax.set(xlabel='Candidate evaluation attempts', ylabel=labels[key], title='Archive-wise best objective by run')
        if ax.has_data(): ax.legend(fontsize=8)
        ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/f'convergence_{key}.png', dpi=180); plt.close(fig)


def run_scenario(name, factor, multiplier, base, scales, config, seeds, out, plots, algorithms=ALGORITHMS):
    data = scenario_inputs(base, factor, multiplier)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'scenario.json', {'scenario':name, 'factor':factor, 'multiplier':multiplier,'controls':{k:v for k,v in data['controls'].items() if k!='vehicle_compatibility'},
               'modeled_demand_kg_day':sum(s['demand'] for s in data['stores'].values()),
               'co2_cap_kg_day':data['controls']['co2_cap'], 'daily_rent_vnd':{j:daily_rent(d,data['controls']) for j,d in data['dcs'].items()}})
    points, history, runs = [], [], []
    for seed in seeds:
        for alg in algorithms:
            rid = f'{alg}_{seed}'
            result = optimize(data, seed, config, algorithm=alg, dimension=dimension(data),
                                 decode=decode, evaluator=evaluate, infeasible_errors=(InfeasibleSolution,),
                                 scales=scales, neighbor=neighbor)
            front, hist = result.pop('pareto'), result.pop('history')
            if config.max_generations is None and result['evals'] != config.budget:
                raise RuntimeError(f'{rid}: candidate budget mismatch')
            if config.max_generations is not None and result['generations'] != config.max_generations:
                raise RuntimeError(f'{rid}: generation limit mismatch')
            history.extend({'run_id':rid,'algorithm':alg,'seed':seed,**h} for h in hist)
            details=[]
            for i,p in enumerate(front,1):
                plan = decode_plan(p.genes, data)
                d = evaluate_details(plan['trips'], data)
                if not d['feasible'] or tuple(d['objectives']) != p.objectives:
                    raise RuntimeError(f'{rid}: decoded Pareto point is not repeatable')
                C,E,T = p.objectives
                row = {'run_id':rid,'algorithm':alg,'seed':seed,'solution_id':i,'C':C,'E':E,'T':T,
                       'direct_share':d['direct_share_network'],'active_dcs':';'.join(d['active_dcs']),
                       'fuel_L':d['fuel_L'],'dc_kwh':d['dc_kwh'],'feasible':True,'LD_vehicles':d['fleet_used']['LD'],'SD_vehicles':d['fleet_used']['SD'],'calendar_max_h':d['max_calendar_completion_h'],
                       **{f'cost_{k}':v for k,v in d['cost_breakdown'].items()},
                       **{f'emission_{k}':v for k,v in d['emission_breakdown'].items()}}
                points.append(row)
                details.append({'solution_id':i,'plan':plan,'details':d})
            write_json(out/f'{rid}.json', {**result,'pareto':details})
            runs.append({'run_id':rid,'algorithm':alg,'seed':seed,'evals':result['evals'],
                         'objective_calls':result['objective_calls'],'feasible_evals':result['feasible_evals'],
                         'feasibility_rate':result['feasible_evals']/result['evals'],'runtime_s':result['runtime_s'],
                         'generations':result['generations'],'pareto_size':len(front),
                         'initial_feasible':result['initial_feasible'],'initial_unique_objectives':result['initial_unique_objectives'],'initial_lhs_count':result['initial_lhs_count'],
                         'unique_objectives':result['unique_objectives'],'initial_guided_count':result['initial_guided_count'],
                         'success':int(result['success']),'first_feasible_evaluation':result['first_feasible_evaluation'],
                         'unique_chromosomes':result['unique_chromosomes'],'unique_route_structures':result['unique_route_structures'],
                         'best_partial_violation':result['best_partial_violation'],'best_complete_violation':result['best_complete_violation'],
                         **{f'repair_{k}':v for k,v in result['repair_diagnostics'].items()},
                         **{f'sa_{k}':v for k,v in result['sa_diagnostics'].items()}})
            print(name, rid, 'evaluations:',result['evals'],'Pareto:',len(front),flush=True)
    # Normalize once per scenario, using all feasible returned points for shared bounds.
    # The pooled nondominated reference is an approximation, not a known true front.
    all_obj = [(r['C'],r['E'],r['T']) for r in points]
    pooled = nondominated(all_obj)
    if all_obj:
        lo = tuple(min(p[i] for p in all_obj) for i in range(3))
        hi = tuple(max(p[i] for p in all_obj) for i in range(3))
        scale = tuple(b-a if b>a else 1.0 for a,b in zip(lo,hi))
        def norm(p): return tuple((x-a)/s for x,a,s in zip(p,lo,scale))
        reference = [norm(p) for p in pooled]
    else:
        lo=hi=scale=None; reference=[]
        def norm(p): raise RuntimeError('No feasible normalization data')
    write_json(out/'metric_reference.json', {'reference_type':'empirical pooled nondominated front',
               'normalization_min':lo,'normalization_max':hi,'normalization_range':scale,
               'hypervolume_reference_normalized':[1.1]*3,'reference_points':len(pooled),
               'warning':'Metrics compare runs within this scenario only; bounds/reference depend on observed results; empty archives are failed searches, not proof of mathematical infeasibility.'})
    csv_file(out/'pooled_reference.csv',[dict(zip(('C','E','T'),p)) for p in pooled],['C','E','T'])
    metrics=[]
    for run in runs:
        approx=nondominated((r['C'],r['E'],r['T']) for r in points if r['run_id']==run['run_id'])
        a=[norm(p) for p in approx]
        metrics.append({**run,'HV':hypervolume_3d(a),'IGD':igd(reference,a),'spacing':spacing(a),
                        'generalized_spread':generalized_spread(reference,a),
                        **{f'min_{k}':min((p[i] for p in approx), default=None) for i,k in enumerate(('C','E','T'))}})
    metric_keys=['HV','IGD','spacing','generalized_spread','runtime_s','feasibility_rate','pareto_size','success','first_feasible_evaluation','unique_chromosomes','unique_route_structures','min_C','min_E','min_T']
    summary=[]
    for alg in algorithms:
        group=[r for r in metrics if r['algorithm']==alg]
        for key in metric_keys:
            values=[r[key] for r in group if r[key] is not None and not pd.isna(r[key])]
            summary.append({'scenario':name,'algorithm':alg,'metric':key,'n_valid':len(values),'n_runs':len(group),
                            'mean':statistics.mean(values) if values else None,
                            'sd':statistics.stdev(values) if len(values)>1 else None,
                            'median':statistics.median(values) if values else None})
    # Equal-weight ideal-distance selection is a descriptive compromise, not a unique optimum.
    representatives=[]
    for alg in (*algorithms,'ALL'):
        subset=[r for r in points if alg=='ALL' or r['algorithm']==alg]
        if subset:
            nd=set(nondominated((r['C'],r['E'],r['T']) for r in subset))
            best=min((r for r in subset if (r['C'],r['E'],r['T']) in nd),
                     key=lambda r:(sum(v*v for v in norm((r['C'],r['E'],r['T']))),r['run_id'],r['solution_id']))
            representatives.append({'selection_scope':alg,**best,
                                    'ideal_distance':math.sqrt(sum(v*v for v in norm((best['C'],best['E'],best['T']))))})
    point_fields=['run_id','algorithm','seed','solution_id','C','E','T','direct_share','active_dcs','fuel_L','dc_kwh','feasible','LD_vehicles','SD_vehicles','calendar_max_h',
                  'cost_facility','cost_dc_handling','cost_transport','cost_refrigeration','cost_spoilage','emission_truck','emission_dc_grid']
    csv_file(out/'pareto.csv',points,point_fields)
    csv_file(out/'history.csv',history,list(history[0]))
    csv_file(out/'runs.csv',runs,list(runs[0]))
    csv_file(out/'metrics.csv',metrics,list(metrics[0]))
    csv_file(out/'algorithm_summary.csv',summary,list(summary[0]))
    csv_file(out/'representative_solutions.csv',representatives,['selection_scope',*point_fields,'ideal_distance'])
    if plots:
        try: make_plots(out,points,history,metrics,algorithms)
        except (ImportError, OSError, RuntimeError) as exc:
            warnings.warn(f'Plots skipped: {exc}. CSV and JSON results retained.')
    return summary, [{'scenario':name,**r} for r in representatives]


def fresh_output(path):
    path=Path(path).expanduser().resolve()
    counter=0
    while True:
        candidate=path if counter==0 else path.with_name(f'{path.name}_{counter}')
        try:
            candidate.mkdir(parents=True,exist_ok=False)
            return candidate
        except FileExistsError: counter+=1


# ============================================================================
# M5 — Network planning and decision support (post-processing only)
# ============================================================================

M5_ALGORITHM = 'LHS-SA-NSGA-II'


def m5_csv(path, rows, fields=None):
    pd.DataFrame(rows, columns=fields).to_csv(path, index=False, encoding='utf-8-sig')


def m5_fuzzy(points):
    """Sun et al. (2025), Eqs. 46–49, using the selected empirical front bounds.
    Constant objectives receive membership 1 (all alternatives equally good).
    """
    a=np.asarray(points,dtype=float)
    lo=a.min(axis=0); hi=a.max(axis=0); span=hi-lo
    membership=np.ones_like(a)
    np.divide(hi-a,span,out=membership,where=span>0)
    return np.clip(membership,0,1),lo,hi


def m5_plots(out, all_rows, front, recommended, history, budget):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    labels=['Distribution cost (million VND/day)','Operational CO₂ (kg/day)','Maximum delivery time (h)']
    def xyz(rows):
        a=np.array([[r['C'],r['E'],r['T']] for r in rows],float); a[:,0]/=1e6; return a
    a,b=xyz(all_rows),xyz(front); sel=xyz([recommended])[0]
    folder=out/'01_Multi_Objective_Optimization'
    fig=plt.figure(figsize=(9.2,6.8)); ax=fig.add_subplot(111,projection='3d')
    ax.scatter(*a.T,s=27,color='#aab8c4',alpha=.6,label='Per-run archive',depthshade=False)
    other=b[np.array([not r['selected'] for r in front])]
    if len(other):ax.scatter(*other.T,s=95,color='#116b79',marker='D',label='Other pooled non-dominated',depthshade=False)
    ax.scatter(*sel,s=250,marker='*',color='#b56b14',edgecolor='white',linewidth=.8,label='Fuzzy-selected plan',depthshade=False)

    for row,p in zip(front,b): ax.text(*p,row['pareto_id'],fontsize=10)
    ax.set(xlabel=labels[0],ylabel=labels[1],title='LHS-SA-NSGA-II | Three-objective Pareto approximation')
    fig.text(.96,.5,labels[2],rotation=90,ha='center',va='center',fontsize=10)
    ax.xaxis.labelpad=12; ax.yaxis.labelpad=12; ax.zaxis.labelpad=10
    ax.view_init(elev=23,azim=-58); ax.legend(loc='upper left',fontsize=8,frameon=False)
    fig.text(.5,.025,'All objectives minimized • Observed solutions only; no interpolated Pareto surface.',ha='center',fontsize=9,color='#4b5563')
    fig.subplots_adjust(left=.02,right=.89,bottom=.09,top=.92); fig.savefig(folder/'Pareto_Front_3D.png',dpi=220,bbox_inches='tight',pad_inches=.2); plt.close(fig)
    for x,y,name in [(0,1,'Cost_vs_CO2'),(0,2,'Cost_vs_Time'),(1,2,'CO2_vs_Time')]:
        fig,ax=plt.subplots(figsize=(7.5,4.7)); ax.scatter(a[:,x],a[:,y],s=28,color='#aab8c4',alpha=.65,label='Per-run archive')
        if len(other):ax.scatter(other[:,x],other[:,y],s=85,marker='D',color='#116b79',label='Other pooled non-dominated')
        ax.scatter(sel[x],sel[y],s=200,marker='*',color='#b56b14',edgecolor='white',linewidth=.8,zorder=4,label='Fuzzy-selected plan')

        for row,p in zip(front,b): ax.annotate(row['pareto_id'],(p[x],p[y]),xytext=(7,7),textcoords='offset points')
        ax.set(xlabel=labels[x],ylabel=labels[y],title='LHS-SA-NSGA-II | Objective trade-off'); ax.grid(alpha=.2); ax.margins(.12); ax.legend(fontsize=8,frameon=False); fig.tight_layout();fig.savefig(folder/f'{name}.png',dpi=220);plt.close(fig)
    # Objective-wise convergence; three minima may refer to different solutions.
    if history is not None and not history.empty:
        h=history[history.algorithm==M5_ALGORITHM]; seeds=sorted(h.seed.unique())
        if len(seeds):
            grid=np.unique(np.r_[0,np.linspace(0,budget,201).astype(int),budget])
            fig,axs=plt.subplots(1,3,figsize=(14,4.4)); rows=[]
            for i,k in enumerate(['C','E','T']):
                values=[]
                for seed in seeds:
                    run=h[h.seed==seed].sort_values('evals').drop_duplicates('evals',keep='last')
                    ev=run.evals.to_numpy(); val=pd.to_numeric(run[f'min_{k}'],errors='coerce').to_numpy(float)
                    idx=np.searchsorted(ev,grid,side='right')-1
                    values.append(np.where(idx>=0,val[np.maximum(idx,0)],np.nan))
                v=np.array(values); valid=np.isfinite(v); n=valid.sum(axis=0)
                mean=np.divide(np.nansum(v,axis=0),n,out=np.full(len(grid),np.nan),where=n>0)
                ss=np.nansum((v-mean)**2,axis=0); sd=np.sqrt(np.divide(ss,n-1,out=np.full(len(grid),np.nan),where=n>1))
                rows.extend({'objective':k,'candidate_attempts':int(g),'n_valid':int(nn),'mean':m,'sd':s} for g,nn,m,s in zip(grid,n,mean,sd))
                factor=1e6 if k=='C' else 1.; ax=axs[i]
                for line in v: ax.step(grid,line/factor,where='post',color='#aab8c4',alpha=.35,lw=.7)
                ax.step(grid,mean/factor,where='post',color='#116b79',lw=2,label='Mean')
                ax.fill_between(grid,(mean-sd)/factor,(mean+sd)/factor,step='post',color='#116b79',alpha=.15,label='±1 SD')
                ax.set(xlabel='Candidate attempts',ylabel=labels[i],title=['Cost','CO₂ emissions','Delivery time'][i]);ax.grid(alpha=.2);ax.xaxis.set_major_locator(MaxNLocator(5));ax.ticklabel_format(style='plain',axis='y',useOffset=False)
            axs[0].legend(fontsize=8,frameon=False);fig.suptitle(f'LHS-SA-NSGA-II | Objective-wise archive minima ({len(seeds)} runs)',fontsize=14)
            fig.text(.5,.015,'Each curve tracks one objective minimum; the three minima need not belong to a single plan. No forward look.',ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.055,1,.93));fig.savefig(folder/'Objective_Convergence.png',dpi=220);plt.close(fig)
            m5_csv(folder/'Objective_Convergence.csv',rows)


def m5_network_figures(folder, plan, details, data):
    """Schematic flow figures, not road geometries; exact quantities in CSV."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    dec=plan['decisions']; direct=dec['z_ik']; inbound=dec['w_ij']; outbound=dec['q_jk']
    colors={'Supplier':'#285a82','DC':'#116b79','Store':'#596579'}
    def panel(kind):
        ed=[]
        if kind in ('Direct','Integrated'):
            ed.extend((r['i'],r['k'],r['kg'],'Direct delivery') for r in direct)
        if kind in ('Transshipment','Integrated'):
            ed.extend((r['i'],r['j'],r['kg'],'Supplier to DC') for r in inbound)
            ed.extend((r['j'],r['k'],r['kg'],'DC to store allocation') for r in outbound)
        used=set(x for r in ed for x in r[:2]);
        if kind=='Integrated': used.update(details['active_dcs'])
        # Group stores by supplying origin to minimize crossing in the schematic.
        primary={k:min([r for r in ed if r[1]==k],key=lambda r:-r[2])[0] for k in used if any(r[1]==k for r in ed)}
        cols=[[x for x in sorted(used) if data['nodes'][x]['type']==t] for t in ('Supplier','DC','Store')]
        cols[1].sort(key=lambda j:(details['dc_throughput_kg'].get(j,0)<=1e-8,j))
        cols[2].sort(key=lambda k:(primary.get(k,''),k))
        nx=max(map(len,cols),default=1); height=max(5,1.1+.48*nx); fig,ax=plt.subplots(figsize=(12,height));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
        pos={}; xs=[.12,.50,.88]; top=.86; bottom=.12
        for ids,x,t in zip(cols,xs,('Supplier','DC','Store')):
            if not ids: continue
            ax.text(x,.94,t.upper(),ha='center',va='center',fontsize=11,fontweight='bold',color=colors[t])
            for id,y in zip(ids,np.linspace(top,bottom,len(ids)) if len(ids)>1 else [.49]): pos[id]=(x,y)
        for a,b,q,stage in ed:
            x,y=pos[a]; xx,yy=pos[b]; color={'Direct delivery':'#285a82','Supplier to DC':'#b56b14','DC to store allocation':'#116b79'}[stage]
            ax.add_patch(FancyArrowPatch((x+.053,y),(xx-.053,yy),arrowstyle='-|>',mutation_scale=10,lw=1.05,alpha=.65,color=color,connectionstyle='arc3,rad=0'))
            # Direct labels near each destination, transit near mid-edge; exact quantities in tables.
            frac=.78 if stage=='Direct delivery' else .53
            ax.text(x+(xx-x)*frac,y+(yy-y)*frac+.007,f'{q:,.1f}',fontsize=8,ha='center',va='bottom',color=color,bbox=dict(fc='white',ec='none',alpha=.88,pad=.8))
        for id,(x,y) in pos.items():
            t=data['nodes'][id]['type']; idle=t=='DC' and details['dc_throughput_kg'].get(id,0)<=1e-8
            ax.add_patch(FancyBboxPatch((x-.053,y-.018),.106,.036,boxstyle='round,pad=.005,rounding_size=.008',fc='#f1f4f7' if idle else colors[t],ec=colors[t],lw=1.0,zorder=3))
            ax.text(x,y,id+(' (idle)' if idle else ''),ha='center',va='center',fontsize=9,color=colors[t] if idle else 'white',fontweight='bold',zorder=4)
        from matplotlib.lines import Line2D
        style={'Direct delivery':'#285a82','Supplier to DC':'#b56b14','DC to store allocation':'#116b79'}
        legend=[Line2D([0],[0],color=style[k],lw=2,label=k) for k in style if any(e[3]==k for e in ed)]
        if legend: ax.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.055),ncol=len(legend),frameon=False,fontsize=9)
        ax.set_title(f'{kind} distribution | Selected network plan',fontsize=15,pad=18,fontweight='bold')
        ax.text(.5,.035,'Flow quantities in kg/day • Schematic allocation links, not actual road geometry or outbound visit order.',ha='center',fontsize=9,color='#4b5563')
        fig.tight_layout();fig.savefig(folder/f'{kind}_Distribution.png',dpi=220,bbox_inches='tight');plt.close(fig)
    for kind in ('Direct','Transshipment','Integrated'):panel(kind)
    # Show each actual vehicle trip in a separate row, including the modeled return.
    trips=plan['trips']; schedule={r['trip_id']:r for r in details['vehicle_schedule']}
    fig,ax=plt.subplots(figsize=(12,max(4,1.1+.36*len(trips))));ax.axis('off'); ax.set_xlim(0,1);ax.set_ylim(0,len(trips)+1.3)
    ax.text(.02,len(trips)+.8,'TRIP / VEHICLE',weight='bold',fontsize=10);ax.text(.25,len(trips)+.8,'ROUTE (visit sequence)',weight='bold',fontsize=10);ax.text(.82,len(trips)+.8,'LOAD (kg)',weight='bold',fontsize=10)
    for n,r in enumerate(trips):
        y=len(trips)-n; s=schedule[r['trip_id']]; route=list(r['route']);
        if route[-1]!=route[0]:route.append(route[0])
        ax.axhspan(y-.44,y+.44,color='#f1f4f7' if n%2==0 else 'white');ax.text(.02,y,f"{r['trip_id']}  /  {s['vehicle_id']}",va='center',fontsize=9);ax.text(.25,y,'  →  '.join(route),va='center',fontsize=10);ax.text(.82,y,f"{r['flow_kg']:,.2f}",va='center',fontsize=10)
    ax.set_title('Selected plan | Dispatch routes and assigned vehicles',fontsize=15,pad=18,weight='bold');fig.tight_layout();fig.savefig(folder/'Vehicle_Routes.png',dpi=220,bbox_inches='tight');plt.close(fig)


def m5_export(read, names, metadata, base, out, scenario_name, *, plots=True):
    """Read saved run archives and produce independent, replay-validated M5 outputs."""
    prefix=scenario_name+'/'
    scenario=json.loads(read(prefix+'scenario.json')); data=scenario_inputs(base,scenario['factor'],scenario['multiplier'])
    if metadata.get('version')!=VERSION:raise ValueError(f'M5 expects {VERSION} optimization archives; use the matching original version for old results')
    seeds=metadata['seeds']; rows=[]; records={}; run_summary=[]
    for seed in seeds:
        rid=f'{M5_ALGORITHM}_{seed}'; path=prefix+rid+'.json'
        if path not in names: raise ValueError(f'Missing required run archive: {path}')
        run=json.loads(read(path))
        if run['algorithm']!=M5_ALGORITHM or run['seed']!=seed or run['config']!=metadata['config']:
            raise ValueError(f'Run metadata mismatch: {rid}')
        if metadata['comparison_mode']=='equal_candidate_attempts' and run['evals']!=metadata['config']['budget']:raise ValueError(f'Incomplete run: {rid}')
        run_summary.append({'run_id':rid,'seed':seed,'candidate_attempts':run['evals'],'success':bool(run['pareto']),'pareto_size':len(run['pareto'])})
        for sol in run['pareto']:
            sid=int(sol['solution_id']); key=(rid,sid); saved=sol['details']; replay=decode_plan(sol['plan']['genes'],data); d=evaluate_details(replay['trips'],data)
            if not saved['feasible'] or not d['feasible'] or tuple(d['objectives'])!=tuple(saved['objectives']):raise ValueError(f'Pareto replay mismatch: {key}')
            if replay['decisions']!=sol['plan']['decisions'] or replay['trips']!=sol['plan']['trips']:
                # JSON tuples become lists, so compare JSON-normalized structures.
                if json.loads(json.dumps({'decisions':replay['decisions'],'trips':replay['trips']}))!={'decisions':sol['plan']['decisions'],'trips':sol['plan']['trips']}:raise ValueError(f'Plan replay mismatch: {key}')
            C,E,T=d['objectives']; rows.append({'run_id':rid,'seed':seed,'solution_id':sid,'C':C,'E':E,'T':T,'direct_share':d['direct_share_network'],'active_dcs':';'.join(d['active_dcs']),'LD_vehicles':d['fleet_used']['LD'],'SD_vehicles':d['fleet_used']['SD']});records[key]=(replay,d)
    folders=[out/x for x in ['01_Multi_Objective_Optimization','02_Decision_Making','03_Network_Design','04_Algorithm_Validation']]
    for f in folders:f.mkdir(parents=True,exist_ok=False)
    a,b,c,dest=folders
    m5_csv(a/'Run_Status.csv',run_summary)
    fields=['run_id','seed','solution_id','C','E','T','direct_share','active_dcs','LD_vehicles','SD_vehicles']
    m5_csv(a/'Per_Run_Pareto_Archives.csv',rows,fields)
    if not rows:
        write_json(b/'Selection_Status.json',{'status':'no feasible solution found within evaluation budget','scenario':scenario_name,'algorithm':M5_ALGORITHM});return
    nd=nondominated((r['C'],r['E'],r['T']) for r in rows); front=[]
    for i,p in enumerate(nd,1):
        matches=[r for r in rows if (r['C'],r['E'],r['T'])==p]; r=min(matches,key=lambda r:(r['seed'],r['solution_id']))
        front.append({'pareto_id':f'P{i:02d}',**r,'equivalent_objective_count':len(matches)})
    membership,lo,hi=m5_fuzzy(nd)
    for r,mu in zip(front,membership):r.update(gamma_C=float(mu[0]),gamma_E=float(mu[1]),gamma_T=float(mu[2]),satisfaction=float(mu.mean()))
    max_score=max(r['satisfaction'] for r in front); ties=[r for r in front if math.isclose(r['satisfaction'],max_score,rel_tol=0,abs_tol=1e-12)]
    chosen=min(ties,key=lambda r:(r['C'],r['E'],r['T'],r['seed'],r['solution_id']))
    for r in front:r['selected']=r['pareto_id']==chosen['pareto_id']
    m5_csv(a/'Pareto_Solutions.csv',front);m5_csv(b/'Fuzzy_Satisfaction.csv',front)
    write_json(b/'Fuzzy_Method.json',{'source':'Sun, Li & Chen (2025), DOI 10.1007/s40747-025-02021-5, Eqs. 46–49','scope':'unique pooled non-dominated objective tuples from LHS-SA-NSGA-II only','normalization_min':lo.tolist(),'normalization_max':hi.tolist(),'weights':[1/3]*3,'constant_objective_rule':'membership 1 for all alternatives','tie_rule':'equal score within 1e-12: smaller C then E then T then seed then solution_id','tied_pareto_ids':[r['pareto_id'] for r in ties],'limitation':'relative satisfaction on empirical front, not probability, measured satisfaction or global optimum'})
    plan,details=records[(chosen['run_id'],chosen['solution_id'])];dec=plan['decisions']
    write_json(b/'Recommended_Solution.json',{'scenario':scenario_name,'algorithm':M5_ALGORITHM,'selection':chosen,'plan':plan,'details':details})
    write_json(b/'Validation.json',{'all_hybrid_archives_replayed':len(rows),'matching_objective_tuples':len(rows),'matching_decoded_plans':len(rows),'successful_runs':sum(r['success'] for r in run_summary),'total_runs':len(seeds),'pooled_unique_non_dominated':len(front),'optimization_evaluations_added':0,'workbook_sha256':metadata['sha256']})
    roles=[('Minimum cost',min(front,key=lambda r:r['C'])),('Minimum CO2',min(front,key=lambda r:r['E'])),('Minimum time',min(front,key=lambda r:r['T'])),('Fuzzy recommended',chosen)]
    comp=[]
    comp.extend({'role':role,**r} for role,r in roles);m5_csv(b/'Objective_Function_Results.csv',comp)
    def enrich(r):return {**r,**{f'{k}_name':data['nodes'][r[k]]['name'] for k in ('i','j','k') if k in r}}
    m5_csv(c/'Direct_Allocation.csv',[enrich(r) for r in dec['z_ik']],['i','k','kg','i_name','k_name'])
    m5_csv(c/'Transit_Allocation.csv',[enrich(r) for r in dec['q_ijk']],['i','j','k','kg','i_name','j_name','k_name'])
    m5_csv(c/'Inbound_Allocation.csv',[enrich(r) for r in dec['w_ij']],['i','j','kg','i_name','j_name'])
    m5_csv(c/'Outbound_Allocation.csv',[enrich(r) for r in dec['q_jk']],['j','k','kg','j_name','k_name'])
    m5_csv(c/'DC_Selection.csv',[{'dc_id':j,'name':d['name'],'mandatory':d['is_mandatory'],'selected':dec['y_j'][j],'throughput_kg':details['dc_throughput_kg'][j],'capacity_kg':d['cap'],'daily_rent_vnd_if_active':daily_rent(d,data['controls']),'charged_rent_vnd':daily_rent(d,data['controls'])*dec['y_j'][j]} for j,d in sorted(data['dcs'].items())])
    m5_csv(c/'Store_Service.csv',[{'store_id':k,'name':s['name'],'demand_kg':s['demand'],'direct_kg':sum(r['kg'] for r in dec['z_ik'] if r['k']==k),'transit_kg':sum(r['kg'] for r in dec['q_ijk'] if r['k']==k),'direct_share':details['direct_share_by_store'][k],'max_delivery_h':details['store_max_delivery_h'][k]} for k,s in sorted(data['stores'].items())])
    triprows=[]; sched={r['trip_id']:r for r in details['vehicle_schedule']}
    for t in plan['trips']:
        r={k:v for k,v in t.items() if k not in ('route','store_deliveries','vehicle_id')};r['vehicle_class']=t['vehicle_id'];r['capacity_kg']=data['vehicles'][t['vehicle_id']]['payload'];r['load_utilization']=t['flow_kg']/r['capacity_kg']; route=list(t['route']);
        if route[-1]!=route[0]:route.append(route[0])
        r['full_route']=' -> '.join(route);r.update(sched[t['trip_id']]);triprows.append(r)
    m5_csv(c/'Vehicle_Schedule.csv',triprows);m5_csv(c/'Route_Arcs.csv',dec['route_arcs']);m5_csv(c/'Trip_Deliveries.csv',dec['deliveries'])
    m5_csv(c/'Cost_Breakdown.csv',[{'component':k,'VND_day':v} for k,v in details['cost_breakdown'].items()]);m5_csv(c/'Emission_Breakdown.csv',[{'component':k,'kgCO2_day':v} for k,v in details['emission_breakdown'].items()])
    for source,target in [('algorithm_summary.csv','Algorithm_Comparison.csv'),('metrics.csv','Per_Run_Algorithm_Metrics.csv')]:
        if prefix+source in names:(dest/target).write_bytes(read(prefix+source))
    if plots:
        import io
        hist=pd.read_csv(io.BytesIO(read(prefix+'history.csv'))) if prefix+'history.csv' in names else None
        m5_plots(out,rows,front,chosen,hist,metadata['config']['budget']);m5_network_figures(c,plan,details,data)
    (out/'README.txt').write_text('M5 network planning outputs — synchronized flexible fleet; net payload capacities and cost/fuel coefficients from workbook; all stages permit either class.\nPrimary solver: LHS-SA-NSGA-II only. Other algorithms remain validation evidence.\nFuzzy selection follows Sun et al. (2025), Eqs. 46–49; normalization uses the observed hybrid pooled front.\nThe empirical front is not a proof of global optimality. Constant objectives receive membership 1.\nAllocation diagrams are schematic, not actual road paths. Vehicle routes and quantities are in CSV.\nThese are modeled plans, not verified company operating schedules.\nAll output tables preserve full stored numerical precision.\n',encoding='utf-8')
    print(f'M5 {scenario_name}: {len(rows)} saved hybrid solutions, {len(front)} pooled Pareto points; selected {chosen["pareto_id"]} ({chosen["run_id"]}), satisfaction={chosen["satisfaction"]:.6f}',flush=True)


def m5_postprocess(source, excel, out, scenario=None, *, plots=True):
    import zipfile
    source=Path(source).expanduser().resolve(); excel=Path(excel)
    def process(read,names):
        meta=json.loads(read('experiment_config.json'))
        if hashlib.sha256(excel.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('Workbook SHA-256 differs from saved experiment')
        if meta.get('calibration'):raise ValueError('Use a completed non-calibration experiment archive')
        if M5_ALGORITHM not in meta['algorithms']:raise ValueError('No LHS-SA-NSGA-II runs in experiment')
        base=load_inputs(excel);base['controls']['strict_clock']=meta['strict_clock']
        available=[s[0] for s in meta['scenarios']]
        name=scenario or ('base' if 'base' in available else available[0] if len(available)==1 else None)
        if name not in available:raise ValueError(f'Select --scenario from {available}')
        target=fresh_output(out);m5_export(read,names,meta,base,target,name,plots=plots);print('M5 results written to',target.resolve(),flush=True)
    if source.is_dir():
        names={p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
        process(lambda name:(source/name).read_bytes(),names)
    elif source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as z:
            candidates=[n for n in z.namelist() if n.split('/')[-1]=='experiment_config.json']
            if len(candidates)!=1:raise ValueError('ZIP must contain exactly one experiment_config.json')
            prefix=candidates[0][:-len('experiment_config.json')];names={n[len(prefix):] for n in z.namelist() if n.startswith(prefix)}
            process(lambda name:z.read(prefix+name),names)
    else:raise ValueError('Postprocess input must be an existing ZIP or experiment folder')


# ============================================================================
# Experiment entry point and sensitivity summary
# ============================================================================

ALGORITHM = "LHS-SA-NSGA-II"
# All listed factors have implementations in ColdChain_Model.scenario_inputs.
FACTORS = {"none", "co2_cap", "delivery_limit", "demand", "max_new_dcs",
           "diesel", "rent", "electricity", "demand_blend", "supply_ratio",
           "alpha", "product_value", "legacy_rent"}


def load_settings(path):
    settings = copy.deepcopy(DEFAULT_SETTINGS) if path is None else json.loads(path.read_text(encoding="utf-8-sig"))
    if tuple(settings["algorithms"]) != ALGORITHMS:
        raise ValueError("The three reference algorithms must remain unchanged")
    ids = set()
    for row in settings["scenarios"]:
        sid, factor, value = row["id"], row["factor"], row["value"]
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or sid in ids:
            raise ValueError(f"Invalid or duplicate scenario ID: {sid}")
        ids.add(sid)
        if factor not in FACTORS or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{sid}: invalid factor/value")
        if factor == "max_new_dcs":
            if value < 0 or int(value) != value:
                raise ValueError(f"{sid}: max_new_dcs must be a nonnegative integer")
        elif factor == "demand_blend":
            if not 0 <= value <= 1:
                raise ValueError(f"{sid}: demand_blend must be 0–1")
        elif factor == "alpha":
            if value < 0:
                raise ValueError(f"{sid}: alpha cannot be negative")
        elif factor == "none":
            if value != 1:
                raise ValueError(f"{sid}: base factor value must be 1")
        elif value <= 0:
            raise ValueError(f"{sid}: {factor} must be positive")
        if not isinstance(row.get("enabled", True), bool):
            raise ValueError(f"{sid}: enabled must be true or false")
    base_rows = [r for r in settings["scenarios"] if r["id"] == "S00" and r["factor"] == "none"]
    if len(base_rows) != 1 or any(r["factor"] == "none" and r["id"] != "S00" for r in settings["scenarios"]):
        raise ValueError("S00 must be the sole unchanged base case")
    scales = settings["sa_scales"]
    if len(scales) != 3 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in scales):
        raise ValueError("sa_scales must contain three positive finite values (C, E, T)")
    return settings


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


RUN_FIELDS = ["scenario", "label", "seed", "status", "pareto_size",
              "demand_kg_day", "co2_cap_kg_day", "delivery_cap_h", "max_new_dcs",
              "solution_id", "common_score", "C_VND_day", "E_kgCO2_day", "T_h",
              "C_VND_per_kg", "E_kgCO2_per_kg", "demand_fulfillment_pct",
              "direct_kg_day", "direct_pct", "transit_kg_day", "transit_pct",
              "active_dcs", "dc_throughput_json", "dc_utilization_pct_json", "LD_vehicles", "SD_vehicles",
              "LD_dispatches", "SD_dispatches", "dispatches", "distance_km",
              "CO2_slack_kg", "time_slack_h", "runtime_s"]
NUMERIC_METRICS = ["C_VND_day", "E_kgCO2_day", "T_h", "C_VND_per_kg", "E_kgCO2_per_kg",
                   "direct_pct", "transit_pct", "LD_vehicles", "SD_vehicles",
                   "LD_dispatches", "SD_dispatches", "dispatches", "distance_km",
                   "CO2_slack_kg", "time_slack_h", "runtime_s"]


def common_compromise_rows(row, data, out, seeds, scales):
    """One feasible stored solution per run with fixed, common desirability weights.
    This is NOT a new optimization objective or the M5 fuzzy ranking."""
    result = []
    demand = sum(v["demand"] for v in data["stores"].values())
    cap = data["controls"]
    for seed in seeds:
        run = json.loads((out / f"{ALGORITHM}_{seed}.json").read_text(encoding="utf-8"))
        front = run["pareto"]
        record = {"scenario": row["id"], "label": row["label"], "seed": seed,
                  "status": "feasible found" if front else "no feasible solution found within budget",
                  "pareto_size": len(front), "demand_kg_day": demand,
                  "co2_cap_kg_day": cap["co2_cap"], "delivery_cap_h": cap["max_h"],
                  "max_new_dcs": cap["max_new_dcs"], "runtime_s": run["runtime_s"]}
        if front:
            def key(sol):
                obj = sol["details"]["objectives"]
                return (sum(x/s for x, s in zip(obj, scales))/3, *obj, sol["solution_id"])
            chosen = min(front, key=key)
            detail = chosen["details"]
            C, E, T = detail["objectives"]
            trips = chosen["plan"]["trips"]
            dispatches = detail["dispatches_by_class"]
            direct = detail["direct_share_network"]
            throughput = detail["dc_throughput_kg"]
            utilization = {j: 100*x/data["dcs"][j]["cap"] if data["dcs"][j]["cap"] else None
                           for j, x in throughput.items()}
            record.update(solution_id=chosen["solution_id"], common_score=key(chosen)[0],
                          C_VND_day=C, E_kgCO2_day=E, T_h=T,
                          C_VND_per_kg=C/demand, E_kgCO2_per_kg=E/demand,
                          demand_fulfillment_pct=100.0, direct_kg_day=demand*direct, direct_pct=100*direct,
                          transit_kg_day=demand*(1-direct), transit_pct=100*(1-direct),
                          active_dcs=";".join(detail["active_dcs"]),
                          dc_throughput_json=json.dumps(throughput, ensure_ascii=False),
                          dc_utilization_pct_json=json.dumps(utilization, ensure_ascii=False),
                          LD_vehicles=detail["fleet_used"]["LD"], SD_vehicles=detail["fleet_used"]["SD"],
                          LD_dispatches=dispatches["LD"], SD_dispatches=dispatches["SD"],
                          dispatches=sum(dispatches.values()), distance_km=sum(t["roundtrip_km"] for t in trips),
                          CO2_slack_kg=cap["co2_cap"]-E, time_slack_h=cap["max_h"]-T)
        result.append(record)
    return result


def summarize(row, runs):
    feasible = [r for r in runs if r["status"] == "feasible found"]
    record = {"scenario": row["id"], "label": row["label"], "factor": row["factor"],
              "value": row["value"], "successful_runs": len(feasible), "total_runs": len(runs),
              "success_rate_pct": 100*len(feasible)/len(runs),
              "demand_kg_day": runs[0]["demand_kg_day"],
              "co2_cap_kg_day": runs[0]["co2_cap_kg_day"], "delivery_cap_h": runs[0]["delivery_cap_h"],
              "max_new_dcs": runs[0]["max_new_dcs"],
              "status": "feasible found" if feasible else "no feasible solution found within budget"}
    for name in NUMERIC_METRICS:
        sample = [r[name] for r in feasible if name in r]
        record[f"{name}_mean"] = statistics.mean(sample) if sample else None
        record[f"{name}_sd"] = statistics.stdev(sample) if len(sample) > 1 else None
    # Report modal DC configuration and count, not a fictitious average configuration.
    counts = {}
    for r in feasible:
        counts[r["active_dcs"]] = counts.get(r["active_dcs"], 0)+1
    record["dc_configuration_counts_json"] = json.dumps(counts)
    return record


def sensitivity_plots(out, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [
        ("Carbon_Limit", "co2_cap", "CO2 limit (kg/day)", lambda r: r["co2_cap_kg_day"]),
        ("Time_Limit", "delivery_limit", "Delivery limit (h)", lambda r: r["delivery_cap_h"]),
        ("Demand", "demand", "Demand (kg/day)", lambda r: r["demand_kg_day"]),
        ("DC_Expansion", "max_new_dcs", "Maximum new DCs", lambda r: r["max_new_dcs"]),
    ]
    folder = out/"Sensitivity_Charts"
    folder.mkdir(exist_ok=True)
    for name, factor, xlabel, x_value in groups:
        selected = sorted([r for r in summaries if r["factor"] in ("none", factor)], key=x_value)
        if not any(r["factor"] == factor for r in selected):
            continue
        fig, axs = plt.subplots(2,2,figsize=(10,6.8))
        x = list(range(len(selected)))
        labs = [f"{x_value(r):,.0f}" if factor != "delivery_limit" else f"{x_value(r):g}" for r in selected]
        for ax, key, ylabel, div in zip(axs.flat, ("C_VND_day", "E_kgCO2_day", "T_h"), ("Cost (million VND/day)", "CO2 (kg/day)", "Maximum delivery time (h)"), (1e6, 1, 1)):
            for i, r in enumerate(selected):
                mean, sd = r[f"{key}_mean"], r[f"{key}_sd"]
                if mean is not None:
                    ax.errorbar(i,mean/div,yerr=sd/div if sd is not None else None,fmt="o",color="#236b77",capsize=4)
                else:
                    ax.text(i,.05,"No feasible run",transform=ax.get_xaxis_transform(),rotation=75,ha="center",fontsize=8)
            ax.set(ylabel=ylabel, xticks=x, xticklabels=labs, xlabel=xlabel)
            ax.grid(axis="y",alpha=.2)
        ax=axs[1,1]
        ax.bar(x,[r["success_rate_pct"] for r in selected],color="#597b8a")
        ax.set(ylabel="Successful runs (%)",ylim=(0,105),xticks=x,xticklabels=labs,xlabel=xlabel)
        ax.grid(axis="y",alpha=.2)
        fig.suptitle(name.replace("_"," ")+" | LHS-SA-NSGA-II")
        fig.text(.5,.012,"Means ± sample SD of feasible runs; same fixed selection rule. Unsuccessful runs excluded from objective means.",ha="center",fontsize=9)
        fig.tight_layout(rect=(0,.045,1,.95));fig.savefig(folder/f"{name}.png", dpi=200);plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("excel", nargs="?", type=Path, help="Optional Excel input workbook path (default: workbook beside this script)")
    p.add_argument("--config", type=Path, help="Optional JSON override; normally edit DEFAULT_SETTINGS above instead")
    p.add_argument("--phase", choices=("all", "base", "sensitivity"), default=None,
                   help="base (default): S00 only; all: S00 + sensitivity; sensitivity: reuse completed base")
    p.add_argument("--reuse-base", type=Path, help="Completed base output folder; validated then copied, not optimized again")
    p.add_argument("--scenario", nargs="+", help="One or several scenario IDs, e.g. S00 S08. Omit to run all enabled.")
    p.add_argument("--list", action="store_true", help="List configured scenarios and stop")
    p.add_argument("--budget", type=int, help="Override candidate attempts per run, for smoke test only unless declared")
    p.add_argument("--population", type=int)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--out", type=Path)
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()
    args.phase = args.phase or ("all" if args.scenario else "base")
    config_path = args.config.expanduser().resolve() if args.config is not None else None
    config_dir = config_path.parent if config_path is not None else HERE
    settings = load_settings(config_path)
    rows = settings["scenarios"]
    if args.list:
        for r in rows:
            print(r["id"], r["label"], r["factor"], r["value"], "enabled" if r.get("enabled", True) else "disabled")
        return
    if args.scenario and args.phase != "all":
        p.error("--scenario and --phase base/sensitivity cannot be combined")
    if args.phase == "sensitivity" and not args.reuse_base:
        p.error("--phase sensitivity requires --reuse-base PATH; use --phase all for a single complete experiment")
    if args.scenario:
        if len(set(args.scenario)) != len(args.scenario) or not set(args.scenario) <= {r["id"] for r in rows}:
            p.error("--scenario must contain distinct, configured IDs")
        by_id = {r["id"]: r for r in rows}
        rows = [by_id[sid] for sid in args.scenario]
    elif args.phase == "base":
        rows = [r for r in rows if r["id"] == "S00"]
    else:
        rows = [r for r in rows if r.get("enabled", True) or r["id"] == "S00"]
    if not rows:
        p.error("No scenario selected")
    cfg_values = {**asdict(Config()), **settings["config"]}
    if args.budget is not None: cfg_values["budget"] = args.budget
    if args.population is not None: cfg_values["population"] = args.population
    if cfg_values["max_generations"] is not None:
        p.error("This experiment requires max_generations=null (equal candidate attempts)")
    cfg = Config(**cfg_values)
    cfg.validate()
    seeds = settings["seeds"] if args.seeds is None else args.seeds
    if not seeds or any(type(s) is not int for s in seeds) or len(seeds) != len(set(seeds)):
        p.error("Seeds must be a nonempty list of distinct integers")
    scales = tuple(settings["sa_scales"])
    excel = args.excel.expanduser().resolve() if args.excel is not None else (config_dir / settings["dataset"]).resolve()
    base = load_inputs(excel)
    base["controls"]["strict_clock"] = True
    # Defensive check before creating output directory.
    dc_candidates = sum(not d["is_mandatory"] for d in base["dcs"].values())
    for row in rows:
        if row["factor"] == "max_new_dcs" and row["value"] > dc_candidates:
            p.error(f"{row['id']}: max_new_dcs exceeds number of candidate DCs")
    source = args.reuse_base.resolve() if args.reuse_base else None
    if source and not any(r["id"] == "S00" for r in rows):
        p.error("--reuse-base requires S00 among selected scenarios")
    output_request = args.out if args.out is not None else config_dir / settings["output_dir"]
    plots = not args.no_plots
    metadata = {"version": VERSION, "wrapper": "Reference_Only_Single_File_v1",
                "workbook": excel.name, "sha256": hashlib.sha256(excel.read_bytes()).hexdigest(),
                "config": asdict(cfg), "seeds": seeds, "algorithms": list(ALGORITHMS if any(r["id"]=="S00" for r in rows) else (ALGORITHM,)),
                "algorithm_by_scenario": {r["id"]: list(ALGORITHMS if r["id"] == "S00" else (ALGORITHM,)) for r in rows},
                "model_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "SA_scales": scales, "SA_scale_note": settings.get("sa_scale_note", ""),
                "comparison_mode": "equal_candidate_attempts", "calibration": False,
                "plots_enabled": plots, "strict_clock": True, "initialization": "Independent geometry-guided subset shared across methods; selective LHS only in hybrid.",
                "scenarios": [[r["id"], r["factor"], r["value"]] for r in rows],
                "scenario_labels": {r["id"]: r["label"] for r in rows},
                "selection": "Sensitivity summary: one feasible solution per successful run, minimizing mean(C/scaleC,E/scaleE,T/scaleT) within that run's archive. M5: separate within-scenario fuzzy recommendation."}
    if source:
        prior = json.loads((source/"experiment_config.json").read_text(encoding="utf-8"))
        for field in ("version", "sha256", "model_sha256", "runner_sha256", "config", "seeds", "strict_clock", "comparison_mode"):
            if prior.get(field) != metadata[field]:
                p.error(f"Base results mismatch: {field}. Rerun S00 with the current settings.")
        if tuple(prior.get("SA_scales", [])) != scales or prior.get("algorithm_by_scenario", {}).get("S00") != list(ALGORITHMS):
            p.error("Base results have different SA scales or algorithm set")
        if ["S00", "none", 1.0] not in prior.get("scenarios", []):
            p.error("Base results do not contain unchanged S00")
        for seed in seeds:
            for alg in ALGORITHMS:
                run = json.loads((source/"S00"/f"{alg}_{seed}.json").read_text(encoding="utf-8"))
                if run["algorithm"] != alg or run["seed"] != seed or run["evals"] != cfg.budget or run["config"] != asdict(cfg) or tuple(run["scales"]) != scales:
                    p.error(f"Incompatible or incomplete base run: {alg}, {seed}")
        for name in ("algorithm_summary.csv", "representative_solutions.csv", "metrics.csv", "history.csv", "scenario.json"):
            if not (source/"S00"/name).is_file():
                p.error(f"Missing S00 output: {name}")
    out = fresh_output(output_request)
    metadata["reused_s00"] = bool(source)
    total = sum(len(seeds)*len(metadata["algorithm_by_scenario"][r["id"]]) for r in rows)
    new_runs = total - (len(seeds)*len(ALGORITHMS) if source else 0)
    write_json(out/"experiment_config.json", metadata)
    print(f"Output: {out}\n{total} represented runs; {new_runs} new runs × {cfg.budget} candidate attempts", flush=True)
    all_runs, all_summary, all_algorithm_metrics, all_representatives = [], [], [], []
    for row in rows:
        sid, factor, value = row["id"], row["factor"], row["value"]
        print(f"\n[{sid}] {row['label']}", flush=True)
        data = scenario_inputs(base, factor, value)
        algorithms = tuple(metadata["algorithm_by_scenario"][sid])
        if source and sid == "S00":
            print("Reusing validated S00 archives", flush=True)
            shutil.copytree(source/"S00", out/sid, ignore=shutil.ignore_patterns("M5_Network_Design"))
            with (out/sid/"algorithm_summary.csv").open(newline="", encoding="utf-8-sig") as f:
                metrics = list(csv.DictReader(f))
            with (out/sid/"representative_solutions.csv").open(newline="", encoding="utf-8-sig") as f:
                representatives = [{"scenario":sid, **r} for r in csv.DictReader(f)]
            if plots:
                # Re-render base comparison plots if the original base omitted plots.
                m = pd.read_csv(out/sid/"metrics.csv").to_dict("records")
                points = pd.read_csv(out/sid/"pareto.csv").to_dict("records")
                frame = pd.read_csv(out/sid/"history.csv")
                history = frame.astype(object).where(pd.notna(frame), None).to_dict("records")
                make_plots(out/sid, points, history, m, algorithms)
        else:
            metrics, representatives = run_scenario(sid, factor, value, base, scales, cfg, seeds,
                                            out/sid, plots, algorithms)
        all_algorithm_metrics.extend(metrics)
        all_representatives.extend(representatives)
        selected_runs = common_compromise_rows(row, data, out/sid, seeds, scales)
        all_runs.extend(selected_runs)
        all_summary.append(summarize(row, selected_runs))
        # Save incremental combined outputs before M5 rendering so partial results survive.
        write_csv(out/"Sensitivity_Per_Run.csv", all_runs, RUN_FIELDS)
        write_csv(out/"Sensitivity_Summary.csv", all_summary, list(all_summary[0]))
        write_csv(out/"all_scenario_metrics.csv", all_algorithm_metrics, list(all_algorithm_metrics[0]))
        if all_representatives:
            write_csv(out/"all_scenario_representatives.csv", all_representatives, list(all_representatives[0]))
        if sid == "S00":
            shutil.copyfile(out/sid/"algorithm_summary.csv", out/"Base_Algorithm_Comparison.csv")
        names = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
        m5_export(lambda path:(out/path).read_bytes(), names, metadata, base,
                        out/sid/"M5_Network_Design", sid, plots=plots)
    base_summary = next((r for r in all_summary if r["scenario"] == "S00"), None)
    if base_summary is not None:
        for r in all_summary:
            for key in ("C_VND_day", "E_kgCO2_day", "T_h", "C_VND_per_kg", "E_kgCO2_per_kg"):
                old = base_summary[f"{key}_mean"]
                new = r[f"{key}_mean"]
                r[f"{key}_change_vs_S00_pct"] = 100*(new/old-1) if old not in (None, 0) and new is not None else None
            r["success_rate_change_vs_S00_pp"] = r["success_rate_pct"]-base_summary["success_rate_pct"]
        write_csv(out/"Sensitivity_Summary.csv", all_summary, list(all_summary[0]))
    if plots and len(all_summary) > 1:
        sensitivity_plots(out, all_summary)
    write_json(out/"Completion_Status.json", {"status": "completed", "scenarios": [r["id"] for r in rows], "represented_runs":total, "new_runs":new_runs})
    print(f"Completed {len(rows)} scenarios.\nOpen: {out/'Sensitivity_Summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
