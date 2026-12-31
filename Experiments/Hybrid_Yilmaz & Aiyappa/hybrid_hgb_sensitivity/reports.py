"""Summaries for the degree-only sensitivity experiment."""
import pandas as pd
from openpyxl.formatting.rule import ColorScaleRule

L = 'Training strength (λ)'
PARAMS = ['Iterations','Maximum leaves','Minimum leaf samples','L2 penalty']
GROUP = ['Sampling',L,'Population','Evaluation']
VAL = 'CRESCENDDI validation'


def select(table):
    # A shortcut probe should try to detect signal in either direction.
    # Choose by validation only and carry that choice to all test panels.
    keys = ['Sampling',L,'Evaluation']
    valid = table[table.Population==VAL].dropna(subset=['Mean absolute gap'])
    best = valid.sort_values(['Mean absolute gap']+PARAMS,
                             ascending=[False,True,True,True,True]).drop_duplicates(keys)
    return table.merge(best[keys+PARAMS],on=keys+PARAMS)


def tables(rows,scores):
    raw = pd.DataFrame(rows)
    if len(raw)!=5184 or raw.duplicated(GROUP[:3]+PARAMS+['Seed']).any():
        raise ValueError('Incomplete or duplicated results')
    df = raw.melt(id_vars=GROUP[:3]+PARAMS+['Seed'],value_vars=scores,
                  var_name='Evaluation',value_name='AUROC')
    df['Gap'] = (df.AUROC-.5).abs()
    # Taking the absolute value before averaging prevents opposite rankings
    # from cancelling between seeds.
    overview = df.groupby(GROUP+PARAMS,as_index=False).agg(**{
        'Mean AUROC':('AUROC','mean'),'Seed SD':('AUROC','std'),
        'Mean absolute gap':('Gap','mean'),'Seeds scored':('AUROC','count')})
    overview.insert(0,'Result',[f'H{i+1:04d}' for i in range(len(overview))])
    sensitivity = overview.groupby(GROUP,as_index=False)['Mean AUROC'].agg(
        ['count','min','mean','max','std']).reset_index(drop=False)
    if 'index' in sensitivity:
        sensitivity = sensitivity.drop(columns='index')
    robustness = overview.groupby(GROUP,as_index=False).agg(**{
        'Mean gap':('Mean absolute gap','mean'),'Maximum gap':('Mean absolute gap','max'),
        'Minimum gap':('Mean absolute gap','min'),'Median gap':('Mean absolute gap','median')})
    effects = []
    for param in PARAMS:
        effect = overview.groupby(GROUP+[param],as_index=False)[['Mean AUROC','Mean absolute gap']].mean()
        effects.append(effect.rename(columns={param:'Value'}).assign(Parameter=param))
    # Compare identical tree settings and seeds before summarising changes.
    keys = ['Sampling','Population','Evaluation']
    pairs = df.pivot(index=keys+PARAMS+['Seed'],columns=L,values='Gap').reset_index()
    pairs['Change'] = pairs[.1]-pairs[0.]
    pairs['Improved'] = pairs.Change < -1e-12
    paired = pairs.groupby(keys+PARAMS,as_index=False)['Change'].mean()
    paired['Improved'] = paired.Change < -1e-12
    weighting = pairs.groupby(keys,as_index=False).agg(**{
        'Mean gap λ=0':(0.,'mean'),'Mean gap λ=0.10':(.1,'mean'),
        'Mean paired change':('Change','mean'),'Seed pairs':('Change','count'),
        'Seed pairs improved':('Improved','sum')})
    weighting = weighting.merge(paired.groupby(keys,as_index=False).agg(**{
        'Settings compared':('Change','count'),'Settings improved':('Improved','sum')}),on=keys)
    heat = overview.pivot(index=GROUP+PARAMS[:2],columns=PARAMS[2:],values='Mean absolute gap')
    heat.columns = [f'Min {a}, L2 {b}' for a,b in heat.columns]
    return dict(hyperparameter_overview=overview,hyperparameter_sensitivity=sensitivity,
                parameter_effects=pd.concat(effects,ignore_index=True),shortcut_robustness=robustness,
                validation_selection=select(overview),training_weighting_sensitivity=weighting,
                gap_heatmaps=heat.reset_index(),per_seed=raw)


def report(dest,rows,scores):
    dest.mkdir(exist_ok=True)
    results = tables(rows,scores)
    with pd.ExcelWriter(dest/'hgb_sensitivity.xlsx',engine='openpyxl') as writer:
        for name,table in results.items():
            table.to_csv(dest/(name+'.csv'),index=False,encoding='utf-8-sig')
            title = name.replace('_',' ').title()
            table.to_excel(writer,sheet_name=title,index=False)
            sheet = writer.sheets[title]
            sheet.freeze_panes='B2'
            sheet.auto_filter.ref=sheet.dimensions
            for cell in sheet[1]:
                sheet.column_dimensions[cell.column_letter].width=max(20,len(cell.value)+4)
            if name=='gap_heatmaps':
                sheet.conditional_formatting.add(f'G2:O{sheet.max_row}',ColorScaleRule(
                    start_type='num',start_value=0,start_color='E0F2FE',
                    end_type='num',end_value=.5,end_color='9A3412'))
