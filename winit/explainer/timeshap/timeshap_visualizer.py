# --------------------------
# Library imports
# --------------------------
import os
import copy
import math
import re
from typing import List

import pandas as pd
import numpy as np

import altair as alt
from altair_saver import save

from config import FEATURE_RANGE, PLOT_FEATURES


# --------------------------
# Defining class for visualizing
# --------------------------
class ExplanationVisualizer:
    """
    Handles the creation and saving of TimeShap visualizations
    """
    def __init__(self, save_dir):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def visualize_explanations(self, target_pid, target_score, 
                              coal_plot_data, coal_prun_idx, 
                              event_data, feat_data, cell_data):
        """
        Generate and save various visualization types for model explanations

        Args:
            target_pid: Target patient ID
            target_score: Model prediction score
            coal_plot_data: Coalition plot data
            coal_prun_idx: Pruning index for coalition
            event_data: Event-level explanation data
            feat_data: Feature-level explanation data
            cell_data: Cell-level explanation data
        """
        save_pth = os.path.join(self.save_dir, f'{target_pid}_Score{target_score}')

        # Save CSV files
        event_data.to_csv(f'{save_pth}_SHAP_event.csv')
        cell_data.to_csv(f'{save_pth}_SHAP_cell.csv')
        
        # Generate and save visualizations
        pruning_chart = self._plot_temp_coalition_pruning(coal_plot_data, coal_prun_idx)
        pruning_chart.save(f'{save_pth}_SHAP_pruning.html')

        event_chart = self._plot_event_heatmap(event_data)
        event_chart.save(f'{save_pth}_SHAP_event.html')

        cell_chart = self._plot_cell_level(cell_data, 
                                         model_features=list(FEATURE_RANGE.keys()), 
                                         plot_features={name: name for name in list(FEATURE_RANGE.keys())})
        cell_chart.save(f'{save_pth}_SHAP_cell.html')

        # Generate feature plots for different categories
        for case in ['vital', 'lab1', 'lab2']:
            feat_data.to_csv(f'{save_pth}_SHAP_feat_{case}.csv')
            feat_chart = self._plot_feat_barplot(feat_data, plot_features=PLOT_FEATURES[case])
            feat_chart.save(f'{save_pth}_SHAP_feat_{case}.html')

    def _plot_temp_coalition_pruning(self, df: pd.DataFrame, pruned_idx: int, 
                                   plot_limit: int = 50, solve_negatives: bool = True):
        """ 
        Plots the coalition explainer process

        Args:
            - df: (pd.DataFrame) Pruning algorithm output
            - pruned_idx: (int) Index where pruning occurs
            - plot_limit: (int) Window size for visualization
            - solve_negatives: (bool) Whether to handle negative importance values
        Returns:
            - Altair char object
        """

        def solve_negatives_method(df):
            """
            Helper function to handel negative importance values
            """
            negative_values = copy.deepcopy(df[df['Shapley Value'] < 0])
            for idx, row in negative_values.iterrows():
                corresponding_row = df[np.logical_and(df['t (event index)'] == row['t (event index)'], ~(df['Coalition'] == row['Coalition']))]
                df.at[corresponding_row.index[0], 'Shapley Value'] = corresponding_row['Shapley Value'].values[0] + row['Shapley Value']
                df.at[idx, 'Shapley Value'] = 0
            return df

        # Filter and process data
        df = df[df['t (event index)'] >= -plot_limit]
        if solve_negatives:
            df = solve_negatives_method(df)

        # Create visualization components
        base = (alt.Chart(df).encode(
            x=alt.X("t (event index)", axis=alt.Axis(title='t (event index)', labelFontSize=15, titleFontSize=15)),
            y=alt.Y("Shapley Value", axis=alt.Axis(titleFontSize=15, grid=True, labelFontSize=15, titleX=-28), scale=alt.Scale(domain=[-0.05, 1], )),
            color=alt.Color('Coalition', scale=alt.Scale(domain=['Sum of contribution of events \u2264 t'], range=["#618FE0"]), 
                            legend=alt.Legend(title=None, labelLimit=0, fillColor="white", labelFontSize=14, symbolStrokeWidth=0,symbolSize=50, orient="top-left"))))

        # Combine visualization components
        area_chart = base.mark_area(opacity=0.5)
        line_chart = base.mark_line()
        line = alt.Chart(pd.DataFrame({'x': [pruned_idx]})).mark_rule(color='#E17560').encode(x='x')

        text1 = alt.Chart(pd.DataFrame({'x': [pruned_idx - 2]})).mark_text(
            text='Pruning', angle=270, color='#E17560', fontSize=15,
            fontWeight='bold').encode(x='x')

        pruning_graph = (area_chart + line_chart + line + text1).properties(width=350,height=225)

        return pruning_graph
    
    def _plot_event_heatmap(self, event_data: pd.DataFrame):
        """ 
        Plots local event explanations

        Args:
            - event_data: (pd.DataFrame) Event global explanations
        """
        event_data = copy.deepcopy(event_data)
        # extract digit to order df by - this is redundant but gives security to the method
        event_data['idx'] = event_data['Feature'].apply(lambda x: event_data.shape[0] if x == 'Pruned Events' else int(re.findall(r'\d+', x)[0]) - 1)
        event_data = event_data.sort_values('idx')[['Shapley Value', 'Feature']]

        c_range = ["#5f8fd6","#99c3fb","#f5f5f5","#ffaa92","#d16f5b",]

        event_data['row'] = event_data['Feature'].apply(lambda x: event_data.shape[0] if x == 'Pruned Events' else -eval(x.split(':')[0][6:]))
        event_data['column'] = event_data['Feature'].apply(lambda x: 1)
        event_data['rounded'] = event_data['Shapley Value'].apply(lambda x: round(x, 3))
        event_data['rounded_str'] = event_data['Shapley Value'].apply(lambda x: '0.000' if round(x, 3) == 0 else str(round(x, 3)))
        event_data['rounded_str'] = event_data['rounded_str'].apply(lambda x: f'{x}0' if len(x) == 4 else x)

        c = alt.Chart().encode(
            y=alt.Y('Feature:O', axis=alt.Axis(domain=False, labelFontSize=15, title='Event', titleFontSize=15, titleX=-49),
                    sort=list(event_data['Feature'].values), ),
        )

        a = c.mark_rect().encode(
            x=alt.X('column:O',
                    axis=alt.Axis(title='Shapley Value', titleFontSize=15)),
            color=alt.Color('rounded', title=None,
                            legend=alt.Legend(gradientLength=500,   # Original 225
                                            gradientThickness=10, orient='right',
                                            labelFontSize=15),
                            scale=alt.Scale(domain=[-.5, .5], range=c_range))
        )
        b = c.mark_text(align='right', baseline='middle', dx=18, fontSize=15, color='#798184').encode(
            x=alt.X('column:O', axis=alt.Axis(labels=False, title='Shapley Value', domain=False, titleX=43)),
            text='rounded_str'
        )

        event_plot = alt.layer(a, b, data=event_data).properties(
            width=60,
            height=500  # Original 225
        )
        return event_plot

    def _plot_feat_barplot(self, feat_data: pd.DataFrame, top_x_feats: int = 15, 
                          plot_features: dict = None):
        """
        Plots local feature explanations

        Parameters:
            - feat_data: (pd.DataFrame) Feature explanations
            - top_x_feats: (int) The number of feature to display.
            - plot_features: (dict) Dict containing mapping between model features and display features
        """
        feat_data = copy.deepcopy(feat_data)
        if plot_features:
            plot_features['Pruned Events'] = 'Pruned Events'
            
            # Select features only in plot_features
            feat_data = feat_data[feat_data['Feature'].isin(plot_features.keys()) | (feat_data['Feature'] == 'Pruned Events')]
            
            # Mapping feature's name
            feat_data['Feature'] = feat_data['Feature'].apply(lambda x: plot_features.get(x, x))

        feat_data['sort_col'] = feat_data['Shapley Value'].apply(lambda x: abs(x))

        if top_x_feats is not None and feat_data.shape[0] > top_x_feats:
            sorted_df = feat_data.sort_values('sort_col', ascending=False)
            cutoff_contribution = abs(sorted_df.iloc[4]['Shapley Value'])
            feat_data = feat_data[np.logical_or(feat_data['Shapley Value'] >= cutoff_contribution, feat_data['Shapley Value'] <= -cutoff_contribution)]

        a = alt.Chart(feat_data).mark_bar(size=15, thickness=1).encode(
            y=alt.Y("Feature", axis=alt.Axis(title="Feature", labelFontSize=15,titleFontSize=15, titleX=-61),
                    sort=alt.SortField(field='sort_col', order='descending')),
            x=alt.X('Shapley Value', axis=alt.Axis(grid=True, title="Shapley Value", labelFontSize=15, titleFontSize=15),
                    scale=alt.Scale(domain=[-0.1, 0.4])),
        )

        line = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color='#798184').encode(x='x')

        feature_plot = (a + line).properties(
            width=190,
            height=225
        )
        return feature_plot

    def _plot_cell_level(self, cell_data: pd.DataFrame, model_features: List[str], 
                        plot_features: dict, plot_parameters: dict = {}):
        """
        Plots local feature explanations

        Parameters:
            - cell_data: (pd.DataFrame) Cell level explanations
            - model_features: (int) The number of feature to display.
            - plot_features: (dict) Dict containing mapping between model features and display features
        """
        c_range = ["#5f8fd6", "#99c3fb", "#f5f5f5", "#ffaa92", "#d16f5b"]
        unique_events = [x for x in np.unique(cell_data['Event'].values) if x not in ['Other Events', 'Pruned Events']]
        sort_events = sorted(unique_events, key=lambda x:  re.findall(r'\d+', x)[0], reverse=True)
        unique_feats = [x for x in np.unique(cell_data['Feature'].values) if x not in ['Other Features', 'Pruned Events']]
        if plot_features:
            plot_features = copy.deepcopy(plot_features)
            sort_features = [plot_features[x] for x in model_features if x in unique_feats]
            if 'Other Features' in np.unique(cell_data['Feature'].values):
                plot_features['Other Features'] = 'Other Features'

            if 'Pruned Events' in np.unique(cell_data['Feature'].values):
                plot_features['Pruned Events'] = 'Pruned Events'

            cell_data['Feature'] = cell_data['Feature'].apply(lambda x: plot_features[x])
        else:
            sort_features = [x for x in model_features if x in unique_feats]

        cell_data['rounded'] = cell_data['Shapley Value'].apply(lambda x: round(x, 3))
        cell_data['rounded_str'] = cell_data['Shapley Value'].apply(lambda x: '0.000' if round(x, 3) == 0 else str(round(x, 3)))
        cell_data['rounded_str'] = cell_data['rounded_str'].apply(lambda x: f'{x}0' if len(x) == 4 else x)

        filtered_cell_data = cell_data[~np.logical_and(cell_data['Event'] == 'Pruned Events', cell_data['Feature'] == 'Pruned Events')]

        height = plot_parameters.get('height', 225)
        width = plot_parameters.get('width', 200)
        axis_lims = plot_parameters.get('axis_lim', [-.5, .5])
        fontsize = plot_parameters.get('FontSize', 15)

        c = alt.Chart().encode(
            y=alt.Y('Feature', axis=alt.Axis(domain=False, labelFontSize=fontsize, title=None), sort=sort_features),
        )

        a = c.mark_rect().encode(
            x=alt.X('Event', axis=alt.Axis(titleFontSize=15), sort=sort_events),
            color=alt.Color('rounded', title=None,
                            legend=alt.Legend(gradientLength=height,
                                            gradientThickness=10, orient='right',
                                            labelFontSize=fontsize),
                            scale=alt.Scale(domain=axis_lims, range=c_range))
        )
        b = c.mark_text(align='right', baseline='middle', dx=18, fontSize=15,
                        color='#798184').encode(
                x=alt.X('Event', sort=sort_events,
                        axis=alt.Axis(orient="top", title='Shapley Value', domain=False,
                                    titleY=height + 20, titleX=172, labelAngle=30,
                                    labelFontSize=fontsize, )),
                text='rounded_str',
        )

        cell_plot = alt.layer(a, b, data=filtered_cell_data).properties(
            width=math.ceil(0.8*width),
            height=height
        )

        return cell_plot
