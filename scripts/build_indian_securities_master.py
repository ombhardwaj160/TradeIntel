"""
Builds the comprehensive offline instrument master for Indian equities, ETFs, and indices.
Provides fast, zero-latency local search across listed NSE and BSE securities.
"""

import json
from pathlib import Path

MASTER_FILE = Path("data/master/indian_securities_master.json")
MASTER_FILE.parent.mkdir(parents=True, exist_ok=True)

SECURITIES_MASTER = [
    # --- Top Liquid NSE Equities & NIFTY 100/500 ---
    {"symbol": "RELIANCE", "name": "Reliance Industries Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Energy", "industry": "Oil & Gas / Telecom", "is_fno": True, "series": "EQ"},
    {"symbol": "TCS", "name": "Tata Consultancy Services Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "IT Services", "is_fno": True, "series": "EQ"},
    {"symbol": "INFY", "name": "Infosys Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "IT Consulting", "is_fno": True, "series": "EQ"},
    {"symbol": "HDFCBANK", "name": "HDFC Bank Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Private Bank", "is_fno": True, "series": "EQ"},
    {"symbol": "ICICIBANK", "name": "ICICI Bank Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Private Bank", "is_fno": True, "series": "EQ"},
    {"symbol": "SBIN", "name": "State Bank of India", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Public Bank", "is_fno": True, "series": "EQ"},
    {"symbol": "BHARTIARTL", "name": "Bharti Airtel Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Telecommunication", "industry": "Telecom Services", "is_fno": True, "series": "EQ"},
    {"symbol": "ITC", "name": "ITC Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Staples", "industry": "FMCG / Tobacco", "is_fno": True, "series": "EQ"},
    {"symbol": "KOTAKBANK", "name": "Kotak Mahindra Bank Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Private Bank", "is_fno": True, "series": "EQ"},
    {"symbol": "LT", "name": "Larsen & Toubro Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Infrastructure & Engineering", "is_fno": True, "series": "EQ"},
    {"symbol": "AXISBANK", "name": "Axis Bank Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Private Bank", "is_fno": True, "series": "EQ"},
    {"symbol": "HINDUNILVR", "name": "Hindustan Unilever Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Staples", "industry": "FMCG / Personal Care", "is_fno": True, "series": "EQ"},
    {"symbol": "BAJFINANCE", "name": "Bajaj Finance Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "NBFC / Lending", "is_fno": True, "series": "EQ"},
    {"symbol": "MARUTI", "name": "Maruti Suzuki India Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Automobile", "is_fno": True, "series": "EQ"},
    {"symbol": "BAJAJ-AUTO", "name": "Bajaj Auto Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Two-Wheelers", "is_fno": True, "series": "EQ"},
    {"symbol": "M&M", "name": "Mahindra & Mahindra Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Automobile & Farm", "is_fno": True, "series": "EQ"},
    {"symbol": "SUNPHARMA", "name": "Sun Pharmaceutical Industries Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Healthcare", "industry": "Pharmaceuticals", "is_fno": True, "series": "EQ"},
    {"symbol": "TITAN", "name": "Titan Company Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Jewellery & Watches", "is_fno": True, "series": "EQ"},
    {"symbol": "TRENT", "name": "Trent Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Apparel & Retail", "is_fno": True, "series": "EQ"},
    {"symbol": "ULTRACEMCO", "name": "UltraTech Cement Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Materials", "industry": "Cement", "is_fno": True, "series": "EQ"},
    {"symbol": "ASIANPAINT", "name": "Asian Paints Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Materials", "industry": "Paints & Coatings", "is_fno": True, "series": "EQ"},
    {"symbol": "NTPC", "name": "NTPC Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Utilities", "industry": "Power Generation", "is_fno": True, "series": "EQ"},
    {"symbol": "POWERGRID", "name": "Power Grid Corporation of India Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Utilities", "industry": "Power Transmission", "is_fno": True, "series": "EQ"},
    {"symbol": "TATASTEEL", "name": "Tata Steel Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Materials", "industry": "Steel Manufacturing", "is_fno": True, "series": "EQ"},
    {"symbol": "JSWSTEEL", "name": "JSW Steel Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Materials", "industry": "Steel Manufacturing", "is_fno": True, "series": "EQ"},
    {"symbol": "COALINDIA", "name": "Coal India Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Energy", "industry": "Coal Mining", "is_fno": True, "series": "EQ"},
    {"symbol": "BAJAJFINSV", "name": "Bajaj Finserv Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Insurance / Holding", "is_fno": True, "series": "EQ"},
    {"symbol": "HCLTECH", "name": "HCL Technologies Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "IT Services", "is_fno": True, "series": "EQ"},
    {"symbol": "ONGC", "name": "Oil and Natural Gas Corporation Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Energy", "industry": "Oil Exploration", "is_fno": True, "series": "EQ"},
    {"symbol": "ADANIENT", "name": "Adani Enterprises Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Diversified Trading", "is_fno": True, "series": "EQ"},
    {"symbol": "ADANIPORTS", "name": "Adani Ports and SEZ Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Ports & Logistics", "is_fno": True, "series": "EQ"},
    {"symbol": "TECHM", "name": "Tech Mahindra Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "IT Services", "is_fno": True, "series": "EQ"},
    {"symbol": "WIPRO", "name": "Wipro Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "IT Consulting", "is_fno": True, "series": "EQ"},
    {"symbol": "NESTLEIND", "name": "Nestle India Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Staples", "industry": "Packaged Food", "is_fno": True, "series": "EQ"},
    {"symbol": "GRASIM", "name": "Grasim Industries Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Materials", "industry": "Chemicals & Textiles", "is_fno": True, "series": "EQ"},
    {"symbol": "CIPLA", "name": "Cipla Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Healthcare", "industry": "Pharmaceuticals", "is_fno": True, "series": "EQ"},
    {"symbol": "DRREDDY", "name": "Dr. Reddy's Laboratories Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Healthcare", "industry": "Pharmaceuticals", "is_fno": True, "series": "EQ"},
    {"symbol": "EICHERMOT", "name": "Eicher Motors Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Royal Enfield & Auto", "is_fno": True, "series": "EQ"},
    {"symbol": "APOLLOHOSP", "name": "Apollo Hospitals Enterprise Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Healthcare", "industry": "Hospitals", "is_fno": True, "series": "EQ"},
    {"symbol": "DIVISLAB", "name": "Divi's Laboratories Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Healthcare", "industry": "API Manufacturing", "is_fno": True, "series": "EQ"},
    {"symbol": "TATACONSUM", "name": "Tata Consumer Products Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Staples", "industry": "Food & Beverages", "is_fno": True, "series": "EQ"},
    {"symbol": "SBILIFE", "name": "SBI Life Insurance Co Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Life Insurance", "is_fno": True, "series": "EQ"},
    {"symbol": "HDFCLIFE", "name": "HDFC Life Insurance Co Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Life Insurance", "is_fno": True, "series": "EQ"},
    {"symbol": "BPCL", "name": "Bharat Petroleum Corporation Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Energy", "industry": "Refining & Marketing", "is_fno": True, "series": "EQ"},
    {"symbol": "BRITANNIA", "name": "Britannia Industries Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Staples", "industry": "Bakery Products", "is_fno": True, "series": "EQ"},
    {"symbol": "BEL", "name": "Bharat Electronics Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Defense Aerospace", "is_fno": True, "series": "EQ"},
    {"symbol": "SHREECEM", "name": "Shree Cement Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Materials", "industry": "Cement", "is_fno": True, "series": "EQ"},
    {"symbol": "HEROMOTOCO", "name": "Hero MotoCorp Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Two-Wheelers", "is_fno": True, "series": "EQ"},
    {"symbol": "INDUSINDBK", "name": "IndusInd Bank Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Private Bank", "is_fno": True, "series": "EQ"},
    {"symbol": "VBL", "name": "Varun Beverages Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Staples", "industry": "Beverages", "is_fno": True, "series": "EQ"},

    # --- High-Demand Growth & Midcap NSE Equities (Groww-Style Discoveries) ---
    {"symbol": "HAL", "name": "Hindustan Aeronautics Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Defense & Aerospace", "is_fno": True, "series": "EQ"},
    {"symbol": "IRCTC", "name": "Indian Railway Catering and Tourism Corp Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Railways & Tourism", "is_fno": True, "series": "EQ"},
    {"symbol": "DMART", "name": "Avenue Supermarts Ltd (DMART)", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Department Stores / Retail", "is_fno": False, "series": "EQ"},
    {"symbol": "PIDILITIND", "name": "Pidilite Industries Ltd (Fevicol)", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Materials", "industry": "Adhesives & Chemicals", "is_fno": True, "series": "EQ"},
    {"symbol": "LICI", "name": "Life Insurance Corporation of India (LIC)", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Life Insurance", "is_fno": False, "series": "EQ"},
    {"symbol": "HAVELLS", "name": "Havells India Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Consumer Electricals", "is_fno": True, "series": "EQ"},
    {"symbol": "SIEMENS", "name": "Siemens Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Heavy Electrical Equipment", "is_fno": True, "series": "EQ"},
    {"symbol": "ABB", "name": "ABB India Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Electrification & Automation", "is_fno": True, "series": "EQ"},
    {"symbol": "INDIGO", "name": "InterGlobe Aviation Ltd (IndiGo)", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Airlines & Aviation", "is_fno": True, "series": "EQ"},
    {"symbol": "DLF", "name": "DLF Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Real Estate", "industry": "Real Estate Development", "is_fno": True, "series": "EQ"},
    {"symbol": "GODREJPROP", "name": "Godrej Properties Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Real Estate", "industry": "Residential Real Estate", "is_fno": True, "series": "EQ"},
    {"symbol": "ZOMATO", "name": "Zomato Ltd (Eternal Ltd)", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Food Delivery & Quick Commerce", "is_fno": True, "series": "EQ"},
    {"symbol": "PAYTM", "name": "One97 Communications Ltd (Paytm)", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Fintech & Payments", "is_fno": False, "series": "EQ"},
    {"symbol": "NYKAA", "name": "FSN E-Commerce Ventures Ltd (Nykaa)", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "E-Commerce / Beauty", "is_fno": False, "series": "EQ"},
    {"symbol": "POLICYBZR", "name": "PB Fintech Ltd (Policybazaar)", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Online Insurance Broker", "is_fno": False, "series": "EQ"},
    {"symbol": "DELHIVERY", "name": "Delhivery Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Logistics & Supply Chain", "is_fno": False, "series": "EQ"},
    {"symbol": "TVSMOTOR", "name": "TVS Motor Company Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Two-Wheelers & EV", "is_fno": True, "series": "EQ"},
    {"symbol": "CHOLAFIN", "name": "Cholamandalam Investment and Finance Co Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Vehicle & Home Finance", "is_fno": True, "series": "EQ"},
    {"symbol": "PERSISTENT", "name": "Persistent Systems Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "Software Engineering", "is_fno": True, "series": "EQ"},
    {"symbol": "COFORGE", "name": "Coforge Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "IT Solutions", "is_fno": True, "series": "EQ"},
    {"symbol": "MPHASIS", "name": "Mphasis Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "Cloud & Cognitive", "is_fno": True, "series": "EQ"},
    {"symbol": "LTTS", "name": "L&T Technology Services Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "ER&D Services", "is_fno": True, "series": "EQ"},
    {"symbol": "LTIM", "name": "LTIMindtree Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "Enterprise IT Consulting", "is_fno": True, "series": "EQ"},
    {"symbol": "MAXHEALTH", "name": "Max Healthcare Institute Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Healthcare", "industry": "Hospital Network", "is_fno": False, "series": "EQ"},
    {"symbol": "MANKIND", "name": "Mankind Pharma Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Healthcare", "industry": "Domestic Formulations", "is_fno": False, "series": "EQ"},
    {"symbol": "TORNTPOWER", "name": "Torrent Power Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Utilities", "industry": "Power Distribution", "is_fno": True, "series": "EQ"},
    {"symbol": "TATACHEM", "name": "Tata Chemicals Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Materials", "industry": "Basic Chemistry & Soda Ash", "is_fno": True, "series": "EQ"},
    {"symbol": "TATACOMM", "name": "Tata Communications Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Telecommunication", "industry": "Enterprise Digital Infrastructure", "is_fno": True, "series": "EQ"},
    {"symbol": "TATAELXSI", "name": "Tata Elxsi Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Information Technology", "industry": "Design & Technology Services", "is_fno": True, "series": "EQ"},
    {"symbol": "TATAINVEST", "name": "Tata Investment Corporation Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Investment Company", "is_fno": False, "series": "EQ"},
    {"symbol": "BSE", "name": "BSE Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Stock Exchange", "is_fno": True, "series": "EQ"},
    {"symbol": "CDSL", "name": "Central Depository Services (India) Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Depository Services", "is_fno": True, "series": "EQ"},
    {"symbol": "MCX", "name": "Multi Commodity Exchange of India Ltd", "exchange": "NSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Commodity Exchange", "is_fno": True, "series": "EQ"},

    # --- Premier BSE Listed Equities ---
    {"symbol": "BOMDYEING", "name": "Bombay Dyeing & Mfg Co Ltd", "exchange": "BSE", "asset_class": "EQUITY", "sector": "Consumer Discretionary", "industry": "Textiles & Real Estate", "is_fno": False, "series": "A"},
    {"symbol": "500002", "name": "ABB India Ltd (BSE 500002)", "exchange": "BSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Electrification", "is_fno": False, "series": "A"},
    {"symbol": "500003", "name": "Aegis Logistics Ltd (BSE 500003)", "exchange": "BSE", "asset_class": "EQUITY", "sector": "Energy", "industry": "Gas Logistics", "is_fno": False, "series": "A"},
    {"symbol": "500008", "name": "Amara Raja Energy & Mobility Ltd", "exchange": "BSE", "asset_class": "EQUITY", "sector": "Industrials", "industry": "Batteries & Mobility", "is_fno": False, "series": "A"},
    {"symbol": "500010", "name": "Housing Development Finance Corp (Legacy)", "exchange": "BSE", "asset_class": "EQUITY", "sector": "Financial Services", "industry": "Housing Finance", "is_fno": False, "series": "A"},
    {"symbol": "500020", "name": "Bombay Burmah Trading Corp Ltd", "exchange": "BSE", "asset_class": "EQUITY", "sector": "Consumer Staples", "industry": "Plantations & Investments", "is_fno": False, "series": "A"},

    # --- Indian Exchange Traded Funds (ETFs) ---
    {"symbol": "NIFTYBEES", "name": "Nippon India ETF Nifty 50 BeES", "exchange": "NSE", "asset_class": "INDEX", "sector": "Broad Market", "industry": "Nifty 50 ETF", "is_fno": False, "series": "EQ"},
    {"symbol": "BANKBEES", "name": "Nippon India ETF Bank BeES", "exchange": "NSE", "asset_class": "INDEX", "sector": "Financial Services", "industry": "Banking ETF", "is_fno": False, "series": "EQ"},
    {"symbol": "GOLDBEES", "name": "Nippon India ETF Gold BeES", "exchange": "NSE", "asset_class": "INDEX", "sector": "Commodities", "industry": "Gold ETF", "is_fno": False, "series": "EQ"},
    {"symbol": "ITBEES", "name": "Nippon India ETF Nifty IT", "exchange": "NSE", "asset_class": "INDEX", "sector": "Information Technology", "industry": "IT Sector ETF", "is_fno": False, "series": "EQ"},
    {"symbol": "JUNIORBEES", "name": "Nippon India ETF Junior BeES", "exchange": "NSE", "asset_class": "INDEX", "sector": "Broad Market", "industry": "Nifty Next 50 ETF", "is_fno": False, "series": "EQ"},
    {"symbol": "CPSEETF", "name": "CPSE ETF (PSU Index)", "exchange": "NSE", "asset_class": "INDEX", "sector": "Public Sector", "industry": "Central Public Sector ETF", "is_fno": False, "series": "EQ"},
    {"symbol": "AUTOBEES", "name": "Nippon India ETF Nifty Auto", "exchange": "NSE", "asset_class": "INDEX", "sector": "Automobile", "industry": "Auto Sector ETF", "is_fno": False, "series": "EQ"},
    {"symbol": "PHARMABEES", "name": "Nippon India ETF Nifty Pharma", "exchange": "NSE", "asset_class": "INDEX", "sector": "Healthcare", "industry": "Pharma Sector ETF", "is_fno": False, "series": "EQ"},
    {"symbol": "SILVERBEES", "name": "Nippon India ETF Silver BeES", "exchange": "NSE", "asset_class": "INDEX", "sector": "Commodities", "industry": "Silver ETF", "is_fno": False, "series": "EQ"},
    {"symbol": "MON100", "name": "Motilal Oswal Nasdaq 100 ETF", "exchange": "NSE", "asset_class": "INDEX", "sector": "Global Tech", "industry": "Nasdaq ETF", "is_fno": False, "series": "EQ"},

    # --- Core Benchmark Indices & Sector Indices ---
    {"symbol": "NIFTY50", "name": "NIFTY 50 Benchmark Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Broad Market", "industry": "National Benchmark", "is_fno": True, "series": "INDEX"},
    {"symbol": "BANKNIFTY", "name": "NIFTY Bank Banking Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Financial Services", "industry": "Banking Benchmark", "is_fno": True, "series": "INDEX"},
    {"symbol": "NIFTYNEXT50", "name": "NIFTY Next 50 Large-Mid Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Broad Market", "industry": "Junior Nifty", "is_fno": False, "series": "INDEX"},
    {"symbol": "INDIAVIX", "name": "India VIX Market Volatility Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Volatility", "industry": "Market Sentiment", "is_fno": False, "series": "INDEX"},
    {"symbol": "NIFTYIT", "name": "NIFTY IT Sectoral Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Information Technology", "industry": "IT Sector Index", "is_fno": False, "series": "INDEX"},
    {"symbol": "NIFTYAUTO", "name": "NIFTY Auto Sectoral Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Automobile", "industry": "Auto Sector Index", "is_fno": False, "series": "INDEX"},
    {"symbol": "NIFTYPHARMA", "name": "NIFTY Pharma Sectoral Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Healthcare", "industry": "Pharma Sector Index", "is_fno": False, "series": "INDEX"},
    {"symbol": "NIFTYFMCG", "name": "NIFTY FMCG Sectoral Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Consumer Staples", "industry": "FMCG Sector Index", "is_fno": False, "series": "INDEX"},
    {"symbol": "NIFTYMETAL", "name": "NIFTY Metal Sectoral Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Materials", "industry": "Metals & Mining Index", "is_fno": False, "series": "INDEX"},
    {"symbol": "NIFTYREALTY", "name": "NIFTY Realty Sectoral Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Real Estate", "industry": "Realty Sector Index", "is_fno": False, "series": "INDEX"},
    {"symbol": "NIFTYENERGY", "name": "NIFTY Energy Sectoral Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Energy", "industry": "Energy Sector Index", "is_fno": False, "series": "INDEX"},
    {"symbol": "NIFTYPSUBANK", "name": "NIFTY PSU Bank Banking Index", "exchange": "NSE", "asset_class": "INDEX", "sector": "Financial Services", "industry": "PSU Banks Index", "is_fno": False, "series": "INDEX"},
]

def main():
    with open(MASTER_FILE, "w", encoding="utf-8") as f:
        json.dump(SECURITIES_MASTER, f, indent=2)
    print(f"Generated Indian Securities Master at {MASTER_FILE} with {len(SECURITIES_MASTER)} securities.")

if __name__ == "__main__":
    main()
