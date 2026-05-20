# Analyse Folder CSV Documentation

## Project Context

This folder contains analysis-ready CSV files generated from the EMA loneliness pipeline. The goal of this stage is to validate whether daily EMA loneliness data can be used to predict final UCLA loneliness status.

The project uses only the EMA `lonely` field at this stage.

Main prediction goal:

> Predict whether a participant belongs to the final high-loneliness or low-loneliness group using longitudinal daily loneliness behavior.

---

# Analyse Folder Location

```text
F:\PythonProject\lonely_update\data\processed\analyse
Input File Used

The analysis files were generated from:

F:\PythonProject\lonely_update\data\processed\ema\daily_loneliness_with_targets.csv

This file contains daily loneliness records merged with final UCLA loneliness scores and labels.

Each row represents:

one participant on one recorded EMA day

Important columns in the input file:

Column	Meaning
participant	Participant ID
date	Date of EMA record
lonely_count	Number of EMA loneliness responses on that day
lonely_min	Minimum loneliness response that day
lonely_max	Maximum loneliness response that day
lonely_std	Standard deviation of loneliness responses that day
daily_loneliness_score	Rounded daily loneliness average
daily_loneliness_label	Daily high/low loneliness label
ucla_score	Final UCLA loneliness score
loneliness_label	Final UCLA binary label
Files Generated in Analyse Folder

The analysis script generated the following files:

training_readiness_report.txt
participant_level_loneliness_features.csv
group_signal_summary.csv
feature_correlation_matrix.csv
1. participant_level_loneliness_features.csv
Purpose

This is the most important file for model training.

The original daily dataset contains multiple rows per participant. However, the final UCLA loneliness label is participant-level, not day-level. Therefore, training directly on daily rows would create a leakage risk because the same participant could appear in both train and test data.

To avoid this, the daily records were aggregated into one row per participant.

Final structure:

one participant = one row

This file should be used for baseline model training.

Columns and Calculations
participant

Participant identifier.

Example:

Participant_1
days_recorded

Number of daily loneliness records available for that participant.

Formula:

days_recorded = count of daily records for participant

Example:

Participant_1 had 23 recorded days
mean_daily_loneliness

Average daily loneliness score across all recorded days for the participant.

Formula:

mean_daily_loneliness = sum(daily_loneliness_score) / days_recorded

Purpose:

This measures the participant’s overall average loneliness level during the EMA period.

Interpretation:

Higher value = participant generally reported higher loneliness
Lower value = participant generally reported lower loneliness

This was one of the strongest predictors of final UCLA score.

std_daily_loneliness

Standard deviation of the participant’s daily loneliness scores.

Formula:

std_daily_loneliness = standard deviation(daily_loneliness_score)

Purpose:

This measures loneliness variability or instability across days.

Interpretation:

High value = loneliness fluctuated a lot across days
Low value = loneliness was stable

If the participant had only one usable daily value, the standard deviation was filled with 0.

min_daily_loneliness

Minimum daily loneliness score recorded for the participant.

Formula:

min_daily_loneliness = minimum(daily_loneliness_score)

Purpose:

Shows the lowest daily loneliness level observed for that participant.

max_daily_loneliness

Maximum daily loneliness score recorded for the participant.

Formula:

max_daily_loneliness = maximum(daily_loneliness_score)

Purpose:

Shows the highest daily loneliness level observed for that participant.

median_daily_loneliness

Median daily loneliness score for the participant.

Formula:

median_daily_loneliness = median(daily_loneliness_score)

Purpose:

A robust central tendency measure that is less affected by extreme values than the mean.

loneliness_trend_slope

Linear trend of loneliness across time.

The participant’s daily loneliness scores were sorted by date. Then a simple linear regression line was fitted:

y = mx + b

Where:

Symbol	Meaning
y	daily loneliness score
x	day index
m	loneliness trend slope
b	intercept

The slope m was saved as:

loneliness_trend_slope

Interpretation:

Positive slope = loneliness increased over time
Negative slope = loneliness decreased over time
Near-zero slope = loneliness stayed mostly stable

In the current analysis, this feature had weak correlation with final UCLA score.

early_loneliness_mean

Average loneliness score during the first 30% of recorded days.

Formula:

early_loneliness_mean = mean(first 30% of daily_loneliness_score)

Purpose:

Measures early-period loneliness.

Example:

If a participant had 30 recorded days:

first 30% = first 9 days
late_loneliness_mean

Average loneliness score during the last 30% of recorded days.

Formula:

late_loneliness_mean = mean(last 30% of daily_loneliness_score)

Purpose:

Measures late-period loneliness.

Example:

If a participant had 30 recorded days:

last 30% = last 9 days
late_minus_early_loneliness

Difference between late-period loneliness and early-period loneliness.

Formula:

late_minus_early_loneliness = late_loneliness_mean - early_loneliness_mean

Interpretation:

Positive value = participant became lonelier later
Negative value = participant became less lonely later
Near-zero value = little change from early to late period

In the current analysis, this feature had very weak relationship with final UCLA score.

high_loneliness_day_count

Number of days where the participant’s rounded daily loneliness score was high.

Daily high loneliness was defined as:

daily_loneliness_label = 1 if daily_loneliness_score > 5
daily_loneliness_label = 0 if daily_loneliness_score <= 5

Formula:

high_loneliness_day_count = sum(daily_loneliness_label)

Purpose:

Counts how many days the participant experienced high loneliness.

high_loneliness_day_ratio

Proportion of recorded days where the participant had high loneliness.

Formula:

high_loneliness_day_ratio = high_loneliness_day_count / days_recorded

Interpretation:

0.00 = participant never crossed daily high loneliness threshold
1.00 = participant crossed daily high loneliness threshold every recorded day

This was one of the stronger signals related to final UCLA loneliness score.

ucla_score

Final UCLA loneliness score from the end survey.

This is the continuous target score.

Important:

This column should not be used as a model input feature when predicting loneliness_label.

loneliness_label

Final binary UCLA loneliness label.

This is the main classification target.

Current label distribution:

0 = 19 participants
1 = 19 participants

Interpretation:

0 = low final loneliness
1 = high final loneliness

This label is balanced, which is good for model training.

2. group_signal_summary.csv
Purpose

This file summarizes whether participants with final low loneliness and final high loneliness show different EMA behavior.

Rows are grouped by:

loneliness_label

So the file compares:

label 0 participants vs label 1 participants
Columns
loneliness_label

Final UCLA loneliness class.

0 = low final loneliness
1 = high final loneliness
participant_count

Number of participants in each class.

Result:

label 0 = 19 participants
label 1 = 19 participants

This confirms perfect class balance.

mean_daily_loneliness

Average of mean_daily_loneliness within each final label group.

Purpose:

Checks whether participants with high final UCLA loneliness also had higher average daily loneliness.

Current result showed that this feature has meaningful separation between groups.

std_daily_loneliness

Average loneliness variability within each final label group.

Purpose:

Checks whether high final loneliness participants had more unstable loneliness patterns.

mean_trend_slope

Average loneliness trend slope within each final label group.

Purpose:

Checks whether one group showed more increasing or decreasing loneliness over time.

Current finding:

Trend slope was weak, meaning final loneliness is not mainly explained by whether loneliness increased or decreased over time.

mean_late_minus_early

Average late-period minus early-period loneliness difference within each group.

Purpose:

Checks whether high final loneliness participants became lonelier near the end.

Current finding:

This signal was weak, meaning overall loneliness level was more important than early-to-late change.

mean_high_day_ratio

Average proportion of high-loneliness days within each final label group.

Purpose:

Checks whether high UCLA participants had more frequent high-loneliness days.

Current result:

This feature showed useful separation between groups.

mean_ucla_score

Average final UCLA score within each final label group.

Purpose:

Confirms that label 1 participants have higher UCLA scores than label 0 participants.

Current result:

label 0 mean UCLA score = 49.74
label 1 mean UCLA score = 58.26

This confirms the final target labels are meaningful.

3. feature_correlation_matrix.csv
Purpose

This file stores the correlation matrix between participant-level loneliness features.

It helps identify whether features are redundant or whether they provide different information.

Features Included
mean_daily_loneliness
std_daily_loneliness
min_daily_loneliness
max_daily_loneliness
median_daily_loneliness
loneliness_trend_slope
late_minus_early_loneliness
high_loneliness_day_ratio
Why This Matters

If two features are highly correlated, they may be measuring the same pattern.

Example:

mean_daily_loneliness
median_daily_loneliness
high_loneliness_day_ratio

These may be related because participants with high average loneliness often also have more high-loneliness days.

The correlation matrix helps decide:

which features are useful
which features are redundant
whether simple models may work well
whether feature selection is needed
4. training_readiness_report.txt
Purpose

This is a text summary of the full training-readiness analysis.

It documents:

input file used
output files generated
dataset shape
target balance
group signal separation
within-person consistency
between-person variability
correlation with UCLA score
feature redundancy
training recommendation
Key Results Reported
Dataset Shape
Daily rows: 856
Participants in daily data: 38
Participants in feature data: 38
Target Balance
low loneliness label 0 = 19 participants
high loneliness label 1 = 19 participants

This is excellent for binary classification.

Signal Strength

Correlation with UCLA score:

mean_daily_loneliness          0.595
std_daily_loneliness           0.272
loneliness_trend_slope         0.096
late_minus_early_loneliness   -0.034
high_loneliness_day_ratio      0.410
Interpretation of Correlations
mean_daily_loneliness
correlation = 0.595

This is the strongest signal.

Participants with higher average daily loneliness tended to have higher final UCLA loneliness scores.

high_loneliness_day_ratio
correlation = 0.410

This is also a meaningful signal.

Participants with more high-loneliness days tended to have higher final UCLA scores.

std_daily_loneliness
correlation = 0.272

This is a moderate signal.

Participants with more loneliness variability had somewhat higher final UCLA scores.

loneliness_trend_slope
correlation = 0.096

This is weak.

The direction of loneliness change over time does not strongly predict final UCLA score.

late_minus_early_loneliness
correlation = -0.034

This is almost no relationship.

The difference between late and early loneliness does not explain final UCLA score well in the current dataset.

Important Modeling Decision

The daily file should not be used directly for model training because the final UCLA label is participant-level.

Wrong approach:

one daily row = one training sample

Why this is wrong:

The same participant would contribute multiple rows, and a random train/test split could place days from the same participant in both train and test sets. This would create participant leakage.

Correct approach:

one participant = one training sample

Therefore, the correct training file is:

participant_level_loneliness_features.csv
Current Dataset Quality Assessment
Check	Result
Target balance	Good
Missingness	Low
Learnable signal	Present
Strongest feature	mean_daily_loneliness
Second strongest feature	high_loneliness_day_ratio
Sample size	Small
Leakage risk	Controlled by participant-level aggregation
Ready for baseline ML	Yes
Ready for deep learning	Not yet