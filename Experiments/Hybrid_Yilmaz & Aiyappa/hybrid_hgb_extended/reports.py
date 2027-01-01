"""Compare tree settings, paired feature sets and training weights."""
import pandas as pd
from openpyxl.formatting.rule import ColorScaleRule

L = 'Training strength (λ)'
F = 'Features'
B = 'Training bins'
D = 'Degree only'
C = 'Degree and common neighbours'
PARAMS = ['Iterations','Maximum leaves','Minimum leaf samples','L2 penalty','Learning rate']
GROUP = [B,'Sampling',L,F,'Population','Evaluation']
VAL = 'CRESCENDDI validation'


def select(table):
    # The degree probe looks for strong rankings in either direction.
    # For the combined model the positive class should rank higher.
    keys = [B,'Sampling',L,F,'Evaluation']
    valid = table.loc[table.Population==VAL].copy()
    valid['Validation objective'] = valid[F].map({D:'Mean absolute gap',C:'Mean AUROC'})
    valid['Validation score'] = valid['Mean absolute gap'].where(valid[F]==D,valid['Mean AUROC'])
    best = valid.dropna(subset=['Validation score']).sort_values(
        ['Validation score']+PARAMS,ascending=[False]+[True]*len(PARAMS)).drop_duplicates(keys)
    return table.merge(best[keys+PARAMS+['Validation objective','Validation score']],on=keys+PARAMS)


def pairs(df):
    # Keep the tree settings and seed identical on the two sides of a comparison.
    keys = [k for k in GROUP if k!=F]+PARAMS
    feat = df.pivot(index=keys+['Seed'],columns=F,values='AUROC')
    feat['Gain'] = feat[C]-feat[D]
    feat['Adjusted'] = feat[C]-(.5+(feat[D]-.5).abs())
    gains = feat.groupby(level=keys).agg(**{
        'Degree AUROC':(D,'mean'),'Combined AUROC':(C,'mean'),
        'Mean paired gain':('Gain','mean'),'Gain SD':('Gain','std'),
        'Direction-adjusted gain':('Adjusted','mean'),'Seeds':('Gain','count')}).reset_index()

    keys = [k for k in GROUP if k!=L]
    paired = df.pivot(index=keys+PARAMS+['Seed'],columns=L,values=['AUROC','Gap'])
    comparisons = []
    for low, high in [(0.,.01),(0.,.1),(.01,.1)]:
        # A negative change in gap means weaker degree discrimination.
        # For combined models also report the ordinary change in AUROC.
        p = pd.DataFrame({'Base gap':paired['Gap',low],'New gap':paired['Gap',high],
                          'AUROC change':paired['AUROC',high]-paired['AUROC',low]})
        p['Change'] = p['New gap']-p['Base gap']
        summary = p.groupby(level=keys).mean().rename(columns={'Change':'Mean gap change'})
        per_setting = p.Change.groupby(level=keys+PARAMS).mean()
        summary['Settings compared'] = per_setting.groupby(level=keys).count()
        summary['Settings with smaller gap'] = (per_setting < -1e-12).groupby(level=keys).sum()
        summary['From λ'],summary['To λ'] = low,high
        comparisons.append(summary.reset_index())
    return gains,pd.concat(comparisons,ignore_index=True)


def tables(rows,scores):
    raw = pd.DataFrame(rows)
    keys = GROUP[:-1]+PARAMS+['Seed']
    if raw.duplicated(keys).any():
        raise ValueError('Duplicate result')
    df = raw.melt(id_vars=keys,value_vars=scores,var_name='Evaluation',value_name='AUROC')
    df['Gap'] = (df.AUROC-.5).abs()
    overview = df.groupby(GROUP+PARAMS,as_index=False).agg(**{
        'Mean AUROC':('AUROC','mean'),'Seed SD':('AUROC','std'),
        'Mean absolute gap':('Gap','mean'),'Seeds scored':('AUROC','count')})
    overview.insert(0,'Result',[f'H{i+1:06d}' for i in range(len(overview))])
    sensitivity = overview.groupby(GROUP)['Mean AUROC'].agg(['count','min','mean','max','std']).reset_index()
    robustness = overview.groupby(GROUP,as_index=False).agg(**{
        'Mean gap':('Mean absolute gap','mean'),'Maximum gap':('Mean absolute gap','max'),
        'Minimum gap':('Mean absolute gap','min'),'Median gap':('Mean absolute gap','median')})
    effects = []
    for param in PARAMS:
        effect = overview.groupby(GROUP+[param],as_index=False)[['Mean AUROC','Mean absolute gap']].mean()
        effects.append(effect.rename(columns={param:'Value'}).assign(Parameter=param))
    heat = overview[overview[F]==D].pivot(index=GROUP+PARAMS[:2]+['Learning rate'],
                    columns=PARAMS[2:4],values='Mean absolute gap')
    heat.columns = [f'Min {a}, L2 {b}' for a,b in heat.columns]
    gains,weight = pairs(df)
    reference = overview.query('Iterations==80 and `Maximum leaves`==15 and `Minimum leaf samples`==50 and `L2 penalty`==1 and `Learning rate`==0.08')
    summary = gains.groupby([k for k in GROUP if k!=F],as_index=False).agg(**{
        'Average gain':('Mean paired gain','mean'),'Minimum gain':('Mean paired gain','min'),
        'Maximum gain':('Mean paired gain','max'),'Mean adjusted gain':('Direction-adjusted gain','mean'),
        'Settings scored':('Direction-adjusted gain','count'),
        'Positive adjusted gains':('Direction-adjusted gain',lambda x:(x>0).sum())})
    return dict(reference_settings=reference, validation_selection=select(overview),
        shortcut_robustness=robustness, training_weighting_sensitivity=weight,
        common_neighbour_summary=summary,hyperparameter_sensitivity=sensitivity,
        parameter_effects=pd.concat(effects,ignore_index=True),gap_heatmaps=heat.reset_index(),
        hyperparameter_overview=overview,common_neighbour_gain=gains,per_seed=raw)


def report(dest,rows,scores):
    dest.mkdir(exist_ok=True)
    results = tables(rows,scores)
    # Keep the three largest tables in CSV so the workbook opens quickly.
    with pd.ExcelWriter(dest/'hgb_extended.xlsx',engine='openpyxl') as writer:
        for name,table in results.items():
            table.to_csv(dest/(name+'.csv'),index=False,encoding='utf-8-sig')
            if name in ('per_seed','common_neighbour_gain','hyperparameter_overview'):
                continue
            title = name.replace('_',' ').title()
            table.to_excel(writer,sheet_name=title,index=False)
            sheet = writer.sheets[title]
            sheet.freeze_panes='B2'
            sheet.auto_filter.ref=sheet.dimensions
            for cell in sheet[1]:
                sheet.column_dimensions[cell.column_letter].width=max(20,len(cell.value)+4)
            if name=='gap_heatmaps':
                sheet.conditional_formatting.add(f'J2:{sheet.cell(1,sheet.max_column).column_letter}{sheet.max_row}',ColorScaleRule(
                    start_type='num',start_value=0,start_color='E0F2FE',
                    end_type='num',end_value=.5,end_color='9A3412'))
