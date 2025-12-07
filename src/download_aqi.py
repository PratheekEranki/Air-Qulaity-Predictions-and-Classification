import os
import time
import math
import json
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone
from dateutil import parser as dtparser
from dotenv import load_dotenv
import hashlib

load_dotenv()
API_KEY = os.getenv("OPENWEATHER_API_KEY")
if not API_KEY:
    raise SystemExit("Set OPENWEATHER_API_KEY in .env")

SESSION = requests.Session()
BASE_GEO = "https://api.openweathermap.org/geo/1.0/direct"
BASE_AIR = "https://api.openweathermap.org/data/2.5/air_pollution"
BASE_WEATHER = "https://api.openweathermap.org/data/2.5/weather"
BASE_ONECALL_TIMEMACHINE = "https://api.openweathermap.org/data/3.0/onecall/timemachine"

# File-based cache to avoid refetching identical API requests
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
API_CACHE_DIR = os.path.join(DATA_DIR, "api_cache")
os.makedirs(API_CACHE_DIR, exist_ok=True)

def _cache_key(url: str, params: dict) -> str:
    params = params or {}
    items = sorted(params.items())
    raw = json.dumps({"url": url, "params": items}, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def _cache_path(url: str, params: dict) -> str:
    return os.path.join(API_CACHE_DIR, f"{_cache_key(url, params)}.json")

def get_with_cache(url: str, params: dict, timeout: int = 30):
    path = _cache_path(url, params)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                cached = json.load(f)
                return cached.get("data", cached)
        except Exception:
            pass
    r = SESSION.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"url": url, "params": params, "data": data}, f, ensure_ascii=False)
    except Exception:
        pass
    return data

def backoff_sleep(i):
    time.sleep(min(2 ** i, 10))  # exponential backoff up to 10s

def get_lat_lon(city, country_code=None, state=None, limit=1):
    """
    Geocode a city name to lat/lon using OWM geocoding API.
    Examples:
      get_lat_lon("Memphis", "US")
      get_lat_lon("Hyderabad", "IN")
    """
    q = city if not country_code else f"{city},{country_code}"
    params = {"q": q, "limit": limit, "appid": API_KEY}
    if state:
        params["state"] = state

    for i in range(3):
        try:
            data = get_with_cache(BASE_GEO, params, timeout=20)
            if data:
                best = data[0]
                return {
                    "city": city,
                    "country": country_code,
                    "state": state,
                    "lat": best["lat"],
                    "lon": best["lon"],
                    "name": best.get("name"),
                }
            return None
        except requests.HTTPError:
            backoff_sleep(i)
    raise SystemExit("Geocoding failed after retries")

def get_air_current(lat, lon):
    """Current air pollution (AQI 1–5 + components)."""
    params = {"lat": lat, "lon": lon, "appid": API_KEY}
    return get_with_cache(BASE_AIR, params, timeout=20)

def get_air_forecast(lat, lon):
    """Forecast air pollution (next hours/days)."""
    url = BASE_AIR + "/forecast"
    params = {"lat": lat, "lon": lon, "appid": API_KEY}
    return get_with_cache(url, params, timeout=20)

def get_air_history(lat, lon, start_unix, end_unix):
    """
    Historical air pollution between [start_unix, end_unix].
    NOTE: Requires appropriate plan. If not available, this may return 401/403/404.
    """
    url = BASE_AIR + "/history"
    params = {"lat": lat, "lon": lon, "start": start_unix, "end": end_unix, "appid": API_KEY}
    try:
        return get_with_cache(url, params, timeout=20)
    except requests.HTTPError as e:
        resp = getattr(e, 'response', None)
        return {"cod": getattr(resp, 'status_code', None), "error": str(e), "lat": lat, "lon": lon, "start": start_unix, "end": end_unix}

def get_weather_current(lat, lon, units="metric"):
    """Current weather (temp, humidity, wind, etc.)."""
    params = {"lat": lat, "lon": lon, "appid": API_KEY, "units": units}
    return get_with_cache(BASE_WEATHER, params, timeout=20)

def get_weather_hourly_history(lat, lon, start_unix, end_unix, units="metric"):
    """
    Fetch hourly historical weather using One Call 3.0 Time Machine endpoint.
    Iterates by day from start to end, aggregates hourly records.
    NOTE: Requires appropriate OpenWeather plan (paid). If unavailable, returns empty list.
    """
    hourly = []
    start_dt = datetime.fromtimestamp(start_unix, tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    end_dt = datetime.fromtimestamp(end_unix, tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    cur_dt = start_dt
    while cur_dt <= end_dt:
        ts = int(cur_dt.timestamp())
        params = {"lat": lat, "lon": lon, "dt": ts, "appid": API_KEY, "units": units}
        try:
            try:
                data = get_with_cache(BASE_ONECALL_TIMEMACHINE, params, timeout=30) or {}
                hours = data.get("hourly", [])
                for h in hours:
                    w_dt = h.get("dt")
                    hourly.append({
                        "w_dt_unix": w_dt,
                        "w_dt_iso_utc": datetime.fromtimestamp(w_dt, tz=timezone.utc).isoformat() if w_dt else None,
                        "temp": h.get("temp"),
                        "feels_like": h.get("feels_like"),
                        "pressure": h.get("pressure"),
                        "humidity": h.get("humidity"),
                        "wind_speed": h.get("wind_speed"),
                        "wind_deg": h.get("wind_deg"),
                        "country": None,
                    })
            except Exception:
                break
        except Exception:
            break
        cur_dt += timedelta(days=1)
    return hourly

def parse_air_list(records, city_label):
    """
    Flatten OWM air pollution 'list' entries into rows.
    Each item:
      {'dt': 169..., 'main': {'aqi': 3}, 'components': {'pm2_5':..., 'no2':..., ...}}
    """
    rows = []
    if not isinstance(records, list):
        return rows
    for item in records:
        dt_unix = item.get("dt")
        dt_iso = datetime.fromtimestamp(dt_unix, tz=timezone.utc).isoformat() if dt_unix else None
        main = item.get("main", {})
        comps = item.get("components", {})
        aqi = main.get("aqi")
        
        # Map AQI numeric (1-5) to category labels for classification
        aqi_label = {1: "Good", 2: "Fair", 3: "Moderate", 4: "Poor", 5: "Very Poor"}.get(aqi, "Unknown")
        
        rows.append({
            "city": city_label,
            "dt_unix": dt_unix,
            "dt_iso_utc": dt_iso,
            "aqi": aqi,
            "aqi_category": aqi_label,  # Target variable for supervised learning
            "co": comps.get("co"),
            "no": comps.get("no"),
            "no2": comps.get("no2"),
            "o3": comps.get("o3"),
            "so2": comps.get("so2"),
            "pm2_5": comps.get("pm2_5"),
            "pm10": comps.get("pm10"),
            "nh3": comps.get("nh3"),
            "data_source": "current",  # Will be overridden for forecast data
        })
    return rows

def parse_weather_current(data, city_label):
    """Flatten selected weather fields."""
    if not data:
        return None
    main = data.get("main", {})
    wind = data.get("wind", {})
    sys = data.get("sys", {})
    dt_unix = data.get("dt")
    dt_iso = datetime.fromtimestamp(dt_unix, tz=timezone.utc).isoformat() if dt_unix else None
    return {
        "city": city_label,
        "w_dt_unix": dt_unix,
        "w_dt_iso_utc": dt_iso,
        "temp": main.get("temp"),
        "feels_like": main.get("feels_like"),
        "pressure": main.get("pressure"),
        "humidity": main.get("humidity"),
        "wind_speed": wind.get("speed"),
        "wind_deg": wind.get("deg"),
        "country": sys.get("country"),
    }

def main():
    # === edit your city list here (city, country_code) ===
    # Expanded list of 200+ cities worldwide for robust ML training dataset
    cities = [
        # United States (50 cities)
        ("New York", "US"),
        ("Los Angeles", "US"),
        ("Chicago", "US"),
        ("Houston", "US"),
        ("Phoenix", "US"),
        ("Philadelphia", "US"),
        ("San Antonio", "US"),
        ("San Diego", "US"),
        ("Dallas", "US"),
        ("San Jose", "US"),
        ("Austin", "US"),
        ("Jacksonville", "US"),
        ("Fort Worth", "US"),
        ("Columbus", "US"),
        ("Charlotte", "US"),
        ("San Francisco", "US"),
        ("Indianapolis", "US"),
        ("Seattle", "US"),
        ("Denver", "US"),
        ("Washington", "US"),
        ("Boston", "US"),
        ("Nashville", "US"),
        ("Detroit", "US"),
        ("Portland", "US"),
        ("Las Vegas", "US"),
        ("Memphis", "US"),
        ("Louisville", "US"),
        ("Milwaukee", "US"),
        ("Albuquerque", "US"),
        ("Tucson", "US"),
        ("Fresno", "US"),
        ("Sacramento", "US"),
        ("Kansas City", "US"),
        ("Mesa", "US"),
        ("Atlanta", "US"),
        ("Omaha", "US"),
        ("Colorado Springs", "US"),
        ("Raleigh", "US"),
        ("Miami", "US"),
        ("Oakland", "US"),
        ("Minneapolis", "US"),
        ("Tulsa", "US"),
        ("Cleveland", "US"),
        ("Wichita", "US"),
        ("Arlington", "US"),
        ("New Orleans", "US"),
        ("Bakersfield", "US"),
        ("Tampa", "US"),
        ("Honolulu", "US"),
        ("Anaheim", "US"),
        
        # India (20 cities)
        ("Mumbai", "IN"),
        ("Delhi", "IN"),
        ("Bangalore", "IN"),
        ("Hyderabad", "IN"),
        ("Ahmedabad", "IN"),
        ("Chennai", "IN"),
        ("Kolkata", "IN"),
        ("Pune", "IN"),
        ("Jaipur", "IN"),
        ("Surat", "IN"),
        ("Lucknow", "IN"),
        ("Kanpur", "IN"),
        ("Nagpur", "IN"),
        ("Indore", "IN"),
        ("Bhopal", "IN"),
        ("Patna", "IN"),
        ("Vadodara", "IN"),
        ("Ludhiana", "IN"),
        ("Agra", "IN"),
        ("Nashik", "IN"),
        
        # China (15 cities)
        ("Beijing", "CN"),
        ("Shanghai", "CN"),
        ("Guangzhou", "CN"),
        ("Shenzhen", "CN"),
        ("Chengdu", "CN"),
        ("Chongqing", "CN"),
        ("Tianjin", "CN"),
        ("Wuhan", "CN"),
        ("Dongguan", "CN"),
        ("Hangzhou", "CN"),
        ("Nanjing", "CN"),
        ("Xi'an", "CN"),
        ("Shenyang", "CN"),
        ("Harbin", "CN"),
        ("Qingdao", "CN"),
        
        # Europe (40 cities)
        ("London", "GB"),
        ("Paris", "FR"),
        ("Berlin", "DE"),
        ("Madrid", "ES"),
        ("Rome", "IT"),
        ("Barcelona", "ES"),
        ("Vienna", "AT"),
        ("Hamburg", "DE"),
        ("Munich", "DE"),
        ("Milan", "IT"),
        ("Amsterdam", "NL"),
        ("Brussels", "BE"),
        ("Stockholm", "SE"),
        ("Copenhagen", "DK"),
        ("Oslo", "NO"),
        ("Helsinki", "FI"),
        ("Dublin", "IE"),
        ("Lisbon", "PT"),
        ("Athens", "GR"),
        ("Warsaw", "PL"),
        ("Budapest", "HU"),
        ("Prague", "CZ"),
        ("Bucharest", "RO"),
        ("Sofia", "BG"),
        ("Zurich", "CH"),
        ("Geneva", "CH"),
        ("Lyon", "FR"),
        ("Marseille", "FR"),
        ("Naples", "IT"),
        ("Turin", "IT"),
        ("Valencia", "ES"),
        ("Seville", "ES"),
        ("Krakow", "PL"),
        ("Gothenburg", "SE"),
        ("Rotterdam", "NL"),
        ("Edinburgh", "GB"),
        ("Manchester", "GB"),
        ("Birmingham", "GB"),
        ("Frankfurt", "DE"),
        ("Cologne", "DE"),
        
        # Latin America (20 cities)
        ("Mexico City", "MX"),
        ("Sao Paulo", "BR"),
        ("Rio de Janeiro", "BR"),
        ("Buenos Aires", "AR"),
        ("Lima", "PE"),
        ("Bogota", "CO"),
        ("Santiago", "CL"),
        ("Brasilia", "BR"),
        ("Guadalajara", "MX"),
        ("Monterrey", "MX"),
        ("Medellin", "CO"),
        ("Caracas", "VE"),
        ("Quito", "EC"),
        ("La Paz", "BO"),
        ("Panama City", "PA"),
        ("San Jose", "CR"),
        ("Havana", "CU"),
        ("Santo Domingo", "DO"),
        ("Port-au-Prince", "HT"),
        ("Montevideo", "UY"),
        
        # Asia-Pacific (25 cities)
        ("Tokyo", "JP"),
        ("Seoul", "KR"),
        ("Singapore", "SG"),
        ("Bangkok", "TH"),
        ("Jakarta", "ID"),
        ("Manila", "PH"),
        ("Ho Chi Minh City", "VN"),
        ("Hanoi", "VN"),
        ("Kuala Lumpur", "MY"),
        ("Taipei", "TW"),
        ("Osaka", "JP"),
        ("Kyoto", "JP"),
        ("Busan", "KR"),
        ("Yokohama", "JP"),
        ("Nagoya", "JP"),
        ("Sapporo", "JP"),
        ("Incheon", "KR"),
        ("Daegu", "KR"),
        ("Surabaya", "ID"),
        ("Bandung", "ID"),
        ("Medan", "ID"),
        ("Phnom Penh", "KH"),
        ("Yangon", "MM"),
        ("Dhaka", "BD"),
        ("Karachi", "PK"),
        
        # Middle East (15 cities)
        ("Dubai", "AE"),
        ("Abu Dhabi", "AE"),
        ("Riyadh", "SA"),
        ("Jeddah", "SA"),
        ("Tel Aviv", "IL"),
        ("Istanbul", "TR"),
        ("Ankara", "TR"),
        ("Tehran", "IR"),
        ("Baghdad", "IQ"),
        ("Doha", "QA"),
        ("Kuwait City", "KW"),
        ("Beirut", "LB"),
        ("Amman", "JO"),
        ("Muscat", "OM"),
        ("Manama", "BH"),
        
        # Africa (15 cities)
        ("Cairo", "EG"),
        ("Lagos", "NG"),
        ("Johannesburg", "ZA"),
        ("Nairobi", "KE"),
        ("Casablanca", "MA"),
        ("Algiers", "DZ"),
        ("Addis Ababa", "ET"),
        ("Accra", "GH"),
        ("Dar es Salaam", "TZ"),
        ("Kampala", "UG"),
        ("Khartoum", "SD"),
        ("Luanda", "AO"),
        ("Dakar", "SN"),
        ("Abidjan", "CI"),
        ("Alexandria", "EG"),
        
        # Canada
        ("Toronto", "CA"),
        ("Montreal", "CA"),
        ("Vancouver", "CA"),
        ("Calgary", "CA"),
        ("Edmonton", "CA"),
        ("Ottawa", "CA"),
        
        # Australia & Oceania
        ("Sydney", "AU"),
        ("Melbourne", "AU"),
        ("Brisbane", "AU"),
        ("Perth", "AU"),
        ("Auckland", "NZ"),
        ("Wellington", "NZ"),
    ]

    all_air_rows = []
    all_weather_rows = []
    all_weather_hourly_rows = []
    
    # Collect historical window: April 1, 2025 to November 30, 2025 (UTC)
    start_dt = datetime(2025, 4, 1, 0, 0, 0, tzinfo=timezone.utc)
    end_dt = datetime(2025, 11, 30, 23, 59, 59, tzinfo=timezone.utc)
    start_time = int(start_dt.timestamp())
    end_time = int(end_dt.timestamp())
    
    total_cities = len(cities)
    print(f"🌍 Starting historical data collection for {total_cities} cities worldwide")
    print(f"📅 Time period: {start_dt.date()} to {end_dt.date()} (hourly)")
    print(f"⏱️  Estimated time: depends on API limits and access")
    print(f"📊 Expected records: cities × hours in range")
    print("-" * 70)

    for idx, (city, cc) in enumerate(cities, 1):
        print(f"[{idx}/{total_cities}] {city:20}, {cc}...", end=" ")
        
        geo = get_lat_lon(city, country_code=cc)
        if not geo:
            print(f"⚠️  Could not geocode")
            continue
        lat, lon = geo["lat"], geo["lon"]
        label = f"{geo['name'] or city},{cc}"

        # Get 30 days of HISTORICAL air quality data
        try:
            air_hist = get_air_history(lat, lon, start_time, end_time)
            if isinstance(air_hist, dict) and "list" in air_hist:
                hist_rows = parse_air_list(air_hist.get("list", []), label)
                for r in hist_rows:
                    r["data_source"] = "historical"
                all_air_rows.extend(hist_rows)
                print(f"✓ History({len(hist_rows):3})", end=" ")
            else:
                # log error details if provided
                if isinstance(air_hist, dict) and "cod" in air_hist:
                    print(f"✗ History {air_hist.get('cod')}", end=" ")
                else:
                    print(f"✗ No history", end=" ")
        except Exception as e:
            print(f"✗ Hist err", end=" ")

        # Get current weather (single snapshot)
        try:
            weather_cur = get_weather_current(lat, lon, units="metric")
            wrow = parse_weather_current(weather_cur, label)
            if wrow:
                all_weather_rows.append(wrow)
                print(f"✓ Weather")
        except Exception as e:
            print(f"✗ Weather")

        # Get hourly historical weather (best alignment)
        try:
            w_hist = get_weather_hourly_history(lat, lon, start_time, end_time, units="metric")
            for wh in w_hist:
                wh['city'] = label
            all_weather_hourly_rows.extend(w_hist)
            print(f"✓ WeatherHourly({len(w_hist):3})", end=" ")
        except Exception as e:
            print(f"✗ WeatherHourly", end=" ")

        # be nice to the API (rate limiting)
        time.sleep(1.0)  # Longer delay for historical data requests

    print("-" * 70)
    print(f"✅ Data collection complete!")
    print(f"📊 Air pollution records: {len(all_air_rows):,}")
    print(f"🌡️  Weather records: {len(all_weather_rows):,}")
    
    # merge air + weather (left-join on nearest timestamp if you want more precise merges later)
    air_df = pd.DataFrame(all_air_rows)
    weather_df = pd.DataFrame(all_weather_rows)
    weather_hourly_df = pd.DataFrame(all_weather_hourly_rows)

    # Add derived features for better ML performance
    if not air_df.empty:
        # Extract temporal features from timestamps for pattern discovery
        air_df['dt_datetime'] = pd.to_datetime(air_df['dt_iso_utc'])
        air_df['hour'] = air_df['dt_datetime'].dt.hour
        air_df['day_of_week'] = air_df['dt_datetime'].dt.dayofweek
        air_df['month'] = air_df['dt_datetime'].dt.month
        
        # Calculate total particulate matter (useful feature for clustering)
        air_df['total_pm'] = air_df['pm2_5'].fillna(0) + air_df['pm10'].fillna(0)
        
        # Calculate pollutant ratios (useful for identifying pollution sources)
        air_df['pm2_5_to_pm10_ratio'] = air_df['pm2_5'] / (air_df['pm10'] + 0.001)
        air_df['no2_to_co_ratio'] = air_df['no2'] / (air_df['co'] + 0.001)

    # merge air + weather (nearest timestamp by city with tolerance)
    merged = None
    if not air_df.empty and (not weather_df.empty or not weather_hourly_df.empty):
        # Prepare for nearest merge: round timestamps to hour
        air_df['dt_datetime'] = pd.to_datetime(air_df['dt_iso_utc'])
        if not weather_df.empty:
            weather_df['w_dt_datetime'] = pd.to_datetime(weather_df['w_dt_iso_utc'])
        if not weather_hourly_df.empty:
            weather_hourly_df['w_dt_datetime'] = pd.to_datetime(weather_hourly_df['w_dt_iso_utc'])

        # Sort for asof merge per city
        air_sorted = air_df.sort_values(['city', 'dt_datetime'])
        weather_sorted = (weather_hourly_df if not weather_hourly_df.empty else weather_df).sort_values(['city', 'w_dt_datetime'])

        # Perform group-wise nearest merge with tolerance of 12 hours
        merged_parts = []
        # Pandas deprecation: use 'h' instead of 'H'
        tol = pd.Timedelta('12h')
        for city_name, a_group in air_sorted.groupby('city'):
            w_group = weather_sorted[weather_sorted['city'] == city_name]
            if w_group.empty:
                # fallback: attach NaNs for weather
                import numpy as np
                merged_parts.append(a_group.assign(**{c: np.nan for c in ['w_dt_unix','w_dt_iso_utc','temp','feels_like','pressure','humidity','wind_speed','wind_deg','country']}))
                continue
            # asof requires keys named consistently
            left = a_group[['city','dt_datetime']].rename(columns={'dt_datetime':'merge_time'})
            right = w_group[['city','w_dt_datetime','w_dt_unix','w_dt_iso_utc','temp','feels_like','pressure','humidity','wind_speed','wind_deg','country']].rename(columns={'w_dt_datetime':'merge_time'})
            merged_times = pd.merge_asof(
                left.sort_values('merge_time'),
                right.sort_values('merge_time'),
                on='merge_time',
                by='city',
                tolerance=tol,
                direction='nearest'
            )
            # Reattach original air features
            merged_city = a_group.reset_index(drop=True).join(
                merged_times.drop(columns=['city','merge_time']).reset_index(drop=True)
            )
            merged_parts.append(merged_city)
        merged = pd.concat(merged_parts, ignore_index=True)
        
        # Forward/backward fill weather per city to reduce missingness
        weather_cols = ['w_dt_unix','w_dt_iso_utc','temp','feels_like','pressure','humidity','wind_speed','wind_deg','country']
        merged = merged.sort_values(['city','dt_datetime'])
        # Fix incompatible index from groupby.apply; use transform to preserve the original index
        merged[weather_cols] = (
            merged.groupby('city')[weather_cols]
                  .transform(lambda g: g.ffill().bfill())
        )

        # If time alignment produced all-NaN weather, fallback to city-level averages
        weather_cols = ['temp','feels_like','pressure','humidity','wind_speed','wind_deg','country']
        if merged[weather_cols].isna().all().all() and not weather_df.empty:
            city_stats = (
                weather_df.groupby('city')[['temp','feels_like','pressure','humidity','wind_speed','wind_deg']]
                          .mean()
                          .rename(columns=lambda c: f"city_{c}_mean")
            )
            merged = merged.merge(city_stats, left_on='city', right_index=True, how='left')
            # Use means as coarse features when exact timestamps are unavailable
            merged['temp'] = merged['temp'].fillna(merged.get('city_temp_mean'))
            merged['feels_like'] = merged['feels_like'].fillna(merged.get('city_feels_like_mean'))
            merged['pressure'] = merged['pressure'].fillna(merged.get('city_pressure_mean'))
            merged['humidity'] = merged['humidity'].fillna(merged.get('city_humidity_mean'))
            merged['wind_speed'] = merged['wind_speed'].fillna(merged.get('city_wind_speed_mean'))
            merged['wind_deg'] = merged['wind_deg'].fillna(merged.get('city_wind_deg_mean'))

        # Add weather-pollution interaction features
        if 'temp' in merged.columns and 'humidity' in merged.columns:
            merged['temp_humidity_index'] = merged['temp'] * merged['humidity'] / 100
        if 'wind_speed' in merged.columns and 'pressure' in merged.columns:
            merged['wind_pollution_factor'] = merged['wind_speed'] * merged['pressure'] / 1000

    # save csvs
    # Use project data folder for outputs
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    data_dir = os.path.abspath(data_dir)
    os.makedirs(data_dir, exist_ok=True)
    if not air_df.empty:
        hist_df = air_df[air_df['data_source'] == 'historical'] if 'data_source' in air_df.columns else air_df
        hist_path = os.path.join(data_dir, "air_pollution_history.csv")
        hist_df.to_csv(hist_path, index=False)
        print(f"✓ Saved {hist_path} ({len(hist_df)} rows)")
    if not weather_df.empty:
        wcur_path = os.path.join(data_dir, "weather_current.csv")
        weather_df.to_csv(wcur_path, index=False)
        print(f"✓ Saved {wcur_path} ({len(weather_df)} rows)")
    if not weather_hourly_df.empty:
        whist_path = os.path.join(data_dir, "weather_hourly_history.csv")
        weather_hourly_df.to_csv(whist_path, index=False)
        print(f"✓ Saved {whist_path} ({len(weather_hourly_df)} rows)")
    if merged is not None:
        merged_path = os.path.join(data_dir, "air_weather_merged.csv")
        merged.to_csv(merged_path, index=False)
        print(f"✓ Saved {merged_path} ({len(merged)} rows)")
    
    print("-" * 60)
    print("Dataset summary:")
    if not air_df.empty:
        print(f"  Cities: {air_df['city'].nunique()}")
        # ensure dt_datetime exists
        if 'dt_datetime' not in air_df.columns:
            air_df['dt_datetime'] = pd.to_datetime(air_df['dt_iso_utc'])
        print(f"  Date range: {air_df['dt_datetime'].min()} to {air_df['dt_datetime'].max()}")
        print(f"  AQI distribution:")
        for cat, count in air_df['aqi_category'].value_counts().sort_index().items():
            print(f"    {cat}: {count} ({count/len(air_df)*100:.1f}%)")
    print(f"\n  Core Features: AQI, CO, NO, NO2, O3, SO2, PM2.5, PM10, NH3")
    print(f"  Weather: temp, humidity, pressure, wind_speed")
    print(f"  Derived Features: hour, day_of_week, month, total_pm, ratios, interactions")
    print(f"  Target Variable: 'aqi_category' (Good/Fair/Moderate/Poor/Very Poor)")
    print(f"\n  Ready for:")
    print(f"    ✓ Supervised Learning (KNN, SVM, Decision Tree, Random Forest)")
    print(f"    ✓ Unsupervised Learning (K-Means, DBSCAN, Hierarchical)")
    print(f"    ✓ Dimensionality Reduction (PCA, t-SNE, UMAP)")
    print(f"  🚀 ML model training ready!")
if __name__ == "__main__":
    main()
