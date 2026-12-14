# ============================================================================
# FILE: app.py
# Description: Flask REST API Server for PSX Stock Advisor (Optimized)
# ============================================================================

from flask import Flask, jsonify, request
from flask_cors import CORS
import sys
import os
import concurrent.futures
import time
import pandas as pd

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.data_fetcher import StockDataFetcher
from core.indicators import TechnicalIndicators
from core.news_fetcher import NewsFetcher
from core.prob_engine import ProbEngine
from core.portfolio_ai import PortfolioAI
from core import config

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Initialize components
fetcher = StockDataFetcher()
engine = ProbEngine(fetcher)          # HMM + Bayes net + CSP + signal mapper
news_fetcher = NewsFetcher()

# PSX Stocks List
ALL_PSX_STOCKS = [
    "HBL", "OGDC", "PSO", "ENGRO", "MCB", "UBL", "LUCK", "FFC", "MEBL", "PPL",
    "HUBC", "MARI", "TRG", "SYS", "EFERT", "KAPCO", "NBP", "BAFL", "ABL", "SNGP",
    "POL", "DGKC", "MLCF", "PTC", "KEL", "FCCL", "HASCOL", "APL", "ICI", "DAWH",
    "CHCC", "COLG", "NML", "NESTLE", "FHAM", "PIOC", "PAEL", "BYCO", "SEARL", "SHEL"
]

portfolio_ai = PortfolioAI(engine, ALL_PSX_STOCKS)


def analyze_single_stock_safe(ticker):
    """Probabilistic report for one stock (used by scanner + dashboard)."""
    try:
        return engine.analyze(ticker)
    except Exception as e:
        print(f"[scan] {ticker}: {e}")
        return None


def scan_row(r):
    """Compact row for scanner cards (keeps the original keys the UI expects)."""
    row = {k: r[k] for k in ('ticker', 'model_available', 'price', 'change_percent', 'signal', 'confidence',
                             'rsi', 'volume', 'p_up', 'mu', 'sigma', 'n', 'regime',
                             'csp_pass', 'sector', 'strength')}
    row['reasons'] = r['reasons'][:2]
    return row


def fetcher_df_for_model(data):
    """The model needs raw OHLCV only (it computes its own indicators)."""
    return data[['Open', 'High', 'Low', 'Close', 'Volume']]


@app.route('/')
def index():
    return jsonify({
        'status': 'online',
        'project': 'PSX Stock Advisor API',
        'endpoints': [
            '/api/health',
            '/api/stocks',
            '/api/market-status',
            '/api/stock/<ticker>',
            '/api/market-scan?type=all|buy|sell|hold',
            '/api/portfolio/generate'
        ]
    })
@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'PSX Stock Advisor API is running'})


@app.route('/api/stocks', methods=['GET'])
def get_stocks():
    """Get list of all available PSX stocks"""
    return jsonify({
        'success': True,
        'stocks': ALL_PSX_STOCKS,
        'count': len(ALL_PSX_STOCKS)
    })


@app.route('/api/stock/<ticker>', methods=['GET'])
def get_stock_analysis(ticker):
    """Get detailed analysis for a specific stock"""
    try:
        # Get period from query params (default: 3mo)
        requested_period = request.args.get('period', '3mo')
        
        # KEY FIX: Always fetch longer history (e.g. 1y) to calculate indicators (MACD/SMA) correctly
        # If we only fetch '1mo', MACD (requires 26+ days) will be empty/NaN!
        fetch_period = '1y' 
        if requested_period in ['2y', '5y', 'max']:
            fetch_period = requested_period
            
        # Fetch stock data
        data, error = fetcher.get_stock_data(ticker, fetch_period)
        
        if error or data is None or data.empty:
            return jsonify({
                'success': False,
                'error': error or 'No data available for this stock'
            }), 404
        
        # Add technical indicators (Now using 1y data, so MACD will be valid)
        data = TechnicalIndicators.add_all_indicators(data)
        
        # Filter data to match the requested period for display
        # Slicing logic based on approximate trading days
        days_map = {'1mo': 22, '3mo': 66, '6mo': 132, '1y': 252, '2y': 504, '5y': 1260}
        display_days = days_map.get(requested_period, 66) # Default to 3mo if unknown
        
        if len(data) > display_days and requested_period != 'max':
            display_data = data.tail(display_days)
        else:
            display_data = data # Use all if requested period is long
            
        # Probabilistic decision (trains a missing model on demand for a single stock)
        model = engine.analyze(ticker, df=fetcher_df_for_model(data), auto_train=True, use_cache=False)
        decision, confidence, signals = model['signal'], model['confidence'], model['signals']
        
        # Get latest stats
        latest = data.iloc[-1]
        prev = data.iloc[-2]
        
        latest_price = float(latest['Close'])
        prev_price = float(prev['Close'])
        price_change = latest_price - prev_price
        price_change_pct = (price_change / prev_price) * 100
        
        # High/Low for the SELECTED period
        period_high = float(display_data['High'].max())
        period_low = float(display_data['Low'].min())
        
        # Prepare chart data
        chart_data = []
        for idx, row in display_data.iterrows():
            # Handle NaN values for JSON (replace with None)
            macd_val = float(row['MACD']) if not pd.isna(row['MACD']) else None
            sig_val = float(row['MACD_Signal']) if not pd.isna(row['MACD_Signal']) else None
            hist_val = float(row['MACD_Hist']) if not pd.isna(row['MACD_Hist']) else None
            sma5_val = float(row['SMA_5']) if not pd.isna(row['SMA_5']) else None
            
            chart_data.append({
                'date': idx.strftime('%Y-%m-%d'),
                'open': float(row['Open']),
                'high': float(row['High']),
                'low': float(row['Low']),
                'close': float(row['Close']),
                'volume': int(row['Volume']),
                'sma_5': sma5_val,
                'sma_20': float(row['SMA_20']) if not pd.isna(row['SMA_20']) else None,
                'rsi': float(row['RSI']) if not pd.isna(row['RSI']) else None,
                'macd': macd_val,
                'macd_signal': sig_val,
                'macd_hist': hist_val
            })
        
        # Get news
        stock_news = news_fetcher.get_news(ticker, limit=10) # Increased limit
        
        return jsonify({
            'success': True,
            'ticker': ticker,
            'analysis': {
                'decision': decision,
                'confidence': confidence,
                'signals': signals
            },
            'model': model,
            'price': {
                'current': latest_price,
                'previous': prev_price,
                'change': price_change,
                'change_percent': price_change_pct,
                'high': period_high, # Period High
                'low': period_low,   # Period Low
                'volume': int(latest['Volume'])
            },
            'indicators': {
                'sma_5': float(latest['SMA_5']) if not pd.isna(latest['SMA_5']) else 0,
                'sma_20': float(latest['SMA_20']) if not pd.isna(latest['SMA_20']) else 0,
                'rsi': float(latest['RSI']) if not pd.isna(latest['RSI']) else 0,
                'macd': float(latest['MACD']) if not pd.isna(latest['MACD']) else 0,
                'macd_signal': float(latest['MACD_Signal']) if not pd.isna(latest['MACD_Signal']) else 0,
                'ema_12': float(latest['EMA_12']) if not pd.isna(latest['EMA_12']) else 0,
                'ema_26': float(latest['EMA_26']) if not pd.isna(latest['EMA_26']) else 0
            },
            'chart_data': chart_data,
            'news': stock_news if stock_news else []
        })
        
    except Exception as e:
        print(f"Error in analysis: {e}") # Debug print
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/portfolio/generate', methods=['POST'])
def generate_portfolio():
    """Generate AI-powered portfolio based on budget and risk level"""
    try:
        data = request.get_json()
        
        # Validate input
        if not data or 'budget' not in data:
            return jsonify({
                'success': False,
                'error': 'Budget is required'
            }), 400
        
        budget = float(data['budget'])
        risk_level = data.get('risk_level', 'moderate').lower()
        
        # Validate budget
        if budget < 1000:
            return jsonify({
                'success': False,
                'error': 'Budget must be at least PKR 1,000'
            }), 400
        
        # Validate risk level
        if risk_level not in ['conservative', 'moderate', 'aggressive']:
            return jsonify({
                'success': False,
                'error': 'Invalid risk level. Must be conservative, moderate, or aggressive'
            }), 400
        
        # Generate portfolio: CSP -> LP
        portfolio = portfolio_ai.generate_portfolio(budget, risk_level)
        
        return jsonify(portfolio)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/market-scan', methods=['GET'])
def market_scan():
    """Scan market for buy, hold, and sell signals (Parallel Execution)."""
    try:
        scan_type = request.args.get('type', 'all')
        signal_by_type = {'all': None, 'buy': 'BUY', 'sell': 'SELL', 'hold': 'HOLD'}
        if scan_type not in signal_by_type:
            return jsonify({
                'success': False,
                'error': 'Invalid scan type. Must be all, buy, sell, or hold'
            }), 400
        wanted = signal_by_type[scan_type]

        reports = engine.scan(ALL_PSX_STOCKS)          # parallel, cached 15 min
        results = [scan_row(r) for r in reports if wanted is None or r['signal'] == wanted]
        results.sort(key=lambda r: r['strength'], reverse=True)

        return jsonify({
            'success': True,
            'results': results,
            'count': len(results)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/market-status', methods=['GET'])
def market_status():
    """Get overall market status for dashboard"""
    try:
        # Quick scan of top stocks for dashboard
        quick_list = ALL_PSX_STOCKS[:10]  # Just check top 10 for speed on dashboard load
        
        buy_count = 0
        sell_count = 0
        hold_count = 0
        
        # We can implement a caching mechanism here later if needed
        # For now, let's keep it lightweight or rely on the frontend to call market-scan
        
        return jsonify({
            'success': True,
            'total_stocks': len(ALL_PSX_STOCKS),
            'status': 'Open',
            'message': 'Market data ready'
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/news/<ticker>', methods=['GET'])
def get_stock_news(ticker):
    """Get news for a specific stock"""
    try:
        limit = int(request.args.get('limit', 5))
        news = news_fetcher.get_news(ticker, limit=limit)
        
        return jsonify({
            'success': True,
            'ticker': ticker,
            'news': news if news else []
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
    
if __name__ == '__main__':
    import os

    port = int(os.environ.get("PORT", 5000))  # use Railway port if available
    print("=" * 60)
    print("PSX Stock Advisor - Flask API Server (Optimized)")
    print("=" * 60)
    print(f"Server starting on http://0.0.0.0:{port}")
    print(f"API Documentation: http://0.0.0.0:{port}/api/health")
    print("=" * 60)
    
    app.run(debug=False, host='0.0.0.0', port=port)
