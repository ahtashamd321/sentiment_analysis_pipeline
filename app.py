import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sentiment_model import SentimentAnalyzer
from db.mongo_connection import MongoDBHandler
import json
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis Pipeline",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize
@st.cache_resource
def load_analyzer():
    return SentimentAnalyzer()

@st.cache_resource
def load_db():
    return MongoDBHandler()

analyzer = load_analyzer()
db_handler = load_db()

# Sidebar
st.sidebar.title("🎯 Navigation")
page = st.sidebar.radio("Go to", ["Dashboard", "Analyze Text", "Bulk Analysis", "Insights", "Database"])

# Main Title
st.title("📊 Sentiment Analysis Pipeline")
st.markdown("---")

# DASHBOARD PAGE
if page == "Dashboard":
    st.header("📈 Overview Dashboard")
    
    # Load data
    try:
        df = pd.read_csv('data/customer_reviews.csv')
        df.columns = df.columns.str.strip()
        
        # Analyze all reviews
        with st.spinner("Analyzing reviews..."):
            df['Sentiment'] = df['Review'].apply(analyzer.predict_sentiment)
            df['Confidence'] = df['Review'].apply(lambda x: analyzer.get_confidence(x))
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        sentiment_counts = df['Sentiment'].value_counts()
        
        with col1:
            st.metric("Total Reviews", len(df))
        with col2:
            st.metric("Positive", sentiment_counts.get('Positive', 0), 
                     delta=f"{sentiment_counts.get('Positive', 0)/len(df)*100:.1f}%")
        with col3:
            st.metric("Negative", sentiment_counts.get('Negative', 0),
                     delta=f"-{sentiment_counts.get('Negative', 0)/len(df)*100:.1f}%",
                     delta_color="inverse")
        with col4:
            st.metric("Neutral", sentiment_counts.get('Neutral', 0),
                     delta=f"{sentiment_counts.get('Neutral', 0)/len(df)*100:.1f}%")
        
        st.markdown("---")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Sentiment Distribution Pie Chart
            fig_pie = px.pie(
                values=sentiment_counts.values,
                names=sentiment_counts.index,
                title="Sentiment Distribution",
                color=sentiment_counts.index,
                color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'}
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Sentiment Bar Chart
            fig_bar = px.bar(
                x=sentiment_counts.index,
                y=sentiment_counts.values,
                title="Review Count by Sentiment",
                labels={'x': 'Sentiment', 'y': 'Count'},
                color=sentiment_counts.index,
                color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'}
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Confidence Distribution
        st.subheader("📊 Confidence Distribution")
        fig_hist = px.histogram(
            df,
            x='Confidence',
            color='Sentiment',
            title="Prediction Confidence by Sentiment",
            nbins=30,
            color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'}
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        
        # Sample Reviews
        st.subheader("📝 Sample Reviews")
        tab1, tab2, tab3 = st.tabs(["Positive Reviews", "Negative Reviews", "Neutral Reviews"])
        
        with tab1:
            positive_df = df[df['Sentiment'] == 'Positive'].head(10)
            st.dataframe(positive_df[['Review', 'Confidence']], use_container_width=True)
        
        with tab2:
            negative_df = df[df['Sentiment'] == 'Negative'].head(10)
            st.dataframe(negative_df[['Review', 'Confidence']], use_container_width=True)
        
        with tab3:
            neutral_df = df[df['Sentiment'] == 'Neutral'].head(10)
            st.dataframe(neutral_df[['Review', 'Confidence']], use_container_width=True)
            
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")

# ANALYZE TEXT PAGE
elif page == "Analyze Text":
    st.header("🔍 Analyze Individual Text")
    
    text_input = st.text_area("Enter text to analyze:", height=150, 
                              placeholder="Type or paste your review here...")
    
    col1, col2 = st.columns([1, 4])
    with col1:
        analyze_btn = st.button("Analyze", type="primary", use_container_width=True)
    with col2:
        save_to_db = st.checkbox("Save to Database", value=False)
    
    if analyze_btn and text_input:
        with st.spinner("Analyzing..."):
            sentiment = analyzer.predict_sentiment(text_input)
            confidence = analyzer.get_confidence(text_input)
            
            # Display results
            st.markdown("### Results")
            
            col1, col2 = st.columns(2)
            with col1:
                color = {'Positive': 'green', 'Negative': 'red', 'Neutral': 'blue'}[sentiment]
                st.markdown(f"**Sentiment:** :{color}[{sentiment}]")
            with col2:
                st.markdown(f"**Confidence:** {confidence:.2%}")
            
            # Confidence gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=confidence * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Confidence Score"},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 75], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            st.plotly_chart(fig, use_container_width=True)
            
            # Save to database
            if save_to_db:
                try:
                    result = db_handler.insert_review({
                        'review': text_input,
                        'sentiment': sentiment,
                        'confidence': confidence,
                        'timestamp': datetime.now()
                    })
                    st.success("✅ Saved to database!")
                except Exception as e:
                    st.error(f"Error saving to database: {str(e)}")

# BULK ANALYSIS PAGE
elif page == "Bulk Analysis":
    st.header("📂 Bulk Analysis")
    
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df)} reviews")
            
            st.dataframe(df.head(), use_container_width=True)
            
            # Select column
            review_column = st.selectbox("Select review column:", df.columns)
            
            if st.button("Start Analysis", type="primary"):
                with st.spinner("Analyzing reviews..."):
                    progress_bar = st.progress(0)
                    
                    results = []
                    for idx, review in enumerate(df[review_column]):
                        sentiment = analyzer.predict_sentiment(str(review))
                        confidence = analyzer.get_confidence(str(review))
                        results.append({'sentiment': sentiment, 'confidence': confidence})
                        progress_bar.progress((idx + 1) / len(df))
                    
                    df['Sentiment'] = [r['sentiment'] for r in results]
                    df['Confidence'] = [r['confidence'] for r in results]
                    
                    st.success("✅ Analysis complete!")
                    
                    # Display results
                    st.dataframe(df, use_container_width=True)
                    
                    # Download results
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results",
                        data=csv,
                        file_name="sentiment_analysis_results.csv",
                        mime="text/csv"
                    )
                    
                    # Save to database option
                    if st.button("Save All to Database"):
                        try:
                            records = df.to_dict('records')
                            db_handler.insert_many_reviews(records)
                            st.success(f"✅ Saved {len(records)} reviews to database!")
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
                            
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

# INSIGHTS PAGE
elif page == "Insights":
    st.header("💡 Key Insights & Pain Points")
    
    try:
        df = pd.read_csv('data/customer_reviews.csv')
        df.columns = df.columns.str.strip()
        df['Sentiment'] = df['Review'].apply(analyzer.predict_sentiment)
        
        # Word frequency analysis
        from collections import Counter
        import re
        
        def get_word_freq(reviews, top_n=10):
            words = []
            for review in reviews:
                words.extend(re.findall(r'\b\w+\b', str(review).lower()))
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'is', 'it', 'was', 'were'}
            words = [w for w in words if w not in stop_words and len(w) > 3]
            return Counter(words).most_common(top_n)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🔴 Common Pain Points (Negative Reviews)")
            negative_reviews = df[df['Sentiment'] == 'Negative']['Review']
            pain_points = get_word_freq(negative_reviews, 15)
            
            if pain_points:
                pain_df = pd.DataFrame(pain_points, columns=['Word', 'Frequency'])
                fig = px.bar(pain_df, x='Frequency', y='Word', orientation='h',
                            title="Top Words in Negative Reviews",
                            color='Frequency', color_continuous_scale='Reds')
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🟢 Positive Highlights")
            positive_reviews = df[df['Sentiment'] == 'Positive']['Review']
            highlights = get_word_freq(positive_reviews, 15)
            
            if highlights:
                highlight_df = pd.DataFrame(highlights, columns=['Word', 'Frequency'])
                fig = px.bar(highlight_df, x='Frequency', y='Word', orientation='h',
                            title="Top Words in Positive Reviews",
                            color='Frequency', color_continuous_scale='Greens')
                st.plotly_chart(fig, use_container_width=True)
        
        # Actionable Insights
        st.markdown("---")
        st.subheader("🎯 Actionable Insights")
        
        neg_count = len(df[df['Sentiment'] == 'Negative'])
        pos_count = len(df[df['Sentiment'] == 'Positive'])
        
        insights = []
        
        if neg_count > pos_count * 0.3:
            insights.append("⚠️ **High negative sentiment detected** - Immediate action required")
        
        if pain_points:
            top_pain = pain_points[0][0]
            insights.append(f"🔍 **Most mentioned issue:** '{top_pain}' - Focus improvement efforts here")
        
        if pos_count > neg_count:
            insights.append("✅ **Overall positive sentiment** - Maintain current quality standards")
        
        for insight in insights:
            st.markdown(insight)
            
    except Exception as e:
        st.error(f"Error generating insights: {str(e)}")

# DATABASE PAGE
elif page == "Database":
    st.header("🗄️ Database Management")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📊 View All Records", use_container_width=True):
            try:
                records = db_handler.get_all_reviews(limit=100)
                if records:
                    st.dataframe(pd.DataFrame(records), use_container_width=True)
                else:
                    st.info("No records found")
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    with col2:
        if st.button("📈 Database Stats", use_container_width=True):
            try:
                stats = db_handler.get_stats()
                st.json(stats)
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    with col3:
        if st.button("🗑️ Clear Database", use_container_width=True, type="secondary"):
            if st.checkbox("Confirm deletion"):
                try:
                    db_handler.clear_collection()
                    st.success("✅ Database cleared!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>Sentiment Analysis Pipeline | Built with Python, NLTK, MongoDB | 88% Accuracy</p>
    </div>
""", unsafe_allow_html=True)