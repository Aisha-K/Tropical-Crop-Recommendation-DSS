# Import the function from  sibling scripts
import fetch_climate_data
import fetch_price_data
import feature
import pandas as pd
import data_processing
import fetch_soil_data
import train


def main():
    #fetch data
    fetch_climate_data.main(start_batch_one= 1, start_batch_two=-1) #have to run in 2 batches/per/hour due to rate limit)
    #fetch_climate_data.main(start_batch_one=-1, start_batch_two=1) #no need to run, will make api call in predict.py
    #price_scraping.main() #no need
    #fetch_price_data.main() #no need, csv uploaded to repo directly used by data_processing.py
    fetch_soil_data.main()
    
    #process data
    data_processing.main()
    feature.main()

    # train the model and save it
    train.main()

if __name__ == "__main__":
    main()