# Used Car Listings: Data Cleaning and Feature Engineering

Task 2 of a data science internship.

Dataset: VirtualWorks practice dataset (synthetic).

## Files
- Task2_Cleaning.ipynb: data checks and pipeline run
- cleaning_pipeline_starter.py: cleaning function
- used_car_listings.csv: raw data
- used_car_listings_clean.csv: clean data

## Cleaning log
| Step | Before | After | Reason |
|---|---|---|---|
| 1. Exact duplicates dropped | 4269 | 4244 | Repeated rows |
| 2. Re-posted cars dropped | 4244 | 4180 | Same details, new ID |
| 3. Labels fixed | 4180 | 4180 | One spelling per category; missing marked Unknown |
| 4. Types fixed | 4180 | 4180 | Text to numbers |
| 5. Bad price or year dropped | 4180 | 4174 | Price is the target, so not filled; impossible km blanked |
| 6. Missing values filled | 4174 | 4174 | Median by fuel type keeps rows; 0 engine and mileage for electric |

## New features
car_age, km_per_year, age_group, is_first_owner

Categories are one-hot encoded and numeric inputs are scaled.
No train/test split was made. For modelling, split first and fit fills and scaling on training data only.

## How to run
python cleaning_pipeline_starter.py
