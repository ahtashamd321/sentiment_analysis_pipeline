from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import ConnectionFailure, DuplicateKeyError
from datetime import datetime
import os
from dotenv import load_dotenv
import pandas as pd

# Load environment variables
load_dotenv()


class MongoDBHandler:
    """
    MongoDB connection and operations handler for sentiment analysis pipeline
    """
    
    def __init__(self, connection_string=None, db_name="sentiment_analysis_db"):
        """
        Initialize MongoDB connection
        
        Args:
            connection_string: MongoDB connection URI (if None, uses env variable)
            db_name: Database name to use
        """
        # Get connection string from environment or use default
        if connection_string is None:
            connection_string = os.getenv(
                'MONGODB_URI', 
                'mongodb://localhost:27017/'
            )
        
        try:
            # Create MongoDB client
            self.client = MongoClient(connection_string, serverSelectionTimeoutMS=5000)
            
            # Test connection
            self.client.admin.command('ping')
            print("✅ Connected to MongoDB successfully!")
            
            # Select database
            self.db = self.client[db_name]
            
            # Collections
            self.reviews_collection = self.db['reviews']
            self.analytics_collection = self.db['analytics']
            
            # Create indexes
            self._create_indexes()
            
        except ConnectionFailure as e:
            print(f"❌ Failed to connect to MongoDB: {e}")
            print("💡 Make sure MongoDB is running on your system")
            self.client = None
            self.db = None
    
    def _create_indexes(self):
        """
        Create indexes for better query performance
        """
        if self.db is not None:
            # Index on timestamp for time-based queries
            self.reviews_collection.create_index([("timestamp", DESCENDING)])
            
            # Index on sentiment for filtering
            self.reviews_collection.create_index([("sentiment", ASCENDING)])
            
            # Compound index for sentiment and timestamp
            self.reviews_collection.create_index([
                ("sentiment", ASCENDING),
                ("timestamp", DESCENDING)
            ])
    
    def insert_review(self, review_data):
        """
        Insert a single review
        
        Args:
            review_data: Dictionary containing review information
                {
                    'review': str,
                    'sentiment': str,
                    'confidence': float,
                    'timestamp': datetime (optional)
                }
        
        Returns:
            Inserted document ID or None
        """
        if self.db is None:
            print("⚠️ Database not connected")
            return None
        
        try:
            # Add timestamp if not present
            if 'timestamp' not in review_data:
                review_data['timestamp'] = datetime.now()
            
            # Insert document
            result = self.reviews_collection.insert_one(review_data)
            
            return result.inserted_id
            
        except Exception as e:
            print(f"Error inserting review: {e}")
            return None
    
    def insert_many_reviews(self, reviews_list):
        """
        Insert multiple reviews at once
        
        Args:
            reviews_list: List of review dictionaries
        
        Returns:
            List of inserted IDs or None
        """
        if self.db is None:
            print("⚠️ Database not connected")
            return None
        
        try:
            # Add timestamps
            for review in reviews_list:
                if 'timestamp' not in review:
                    review['timestamp'] = datetime.now()
            
            # Insert documents
            result = self.reviews_collection.insert_many(reviews_list)
            
            print(f"✅ Inserted {len(result.inserted_ids)} reviews")
            return result.inserted_ids
            
        except Exception as e:
            print(f"Error inserting reviews: {e}")
            return None
    
    def get_review_by_id(self, review_id):
        """
        Get a single review by ID
        """
        if self.db is None:
            return None
        
        try:
            return self.reviews_collection.find_one({"_id": review_id})
        except Exception as e:
            print(f"Error retrieving review: {e}")
            return None
    
    def get_all_reviews(self, limit=100, skip=0):
        """
        Get all reviews with pagination
        
        Args:
            limit: Maximum number of reviews to return
            skip: Number of reviews to skip
        
        Returns:
            List of review documents
        """
        if self.db is None:
            return []
        
        try:
            reviews = list(
                self.reviews_collection
                .find()
                .sort("timestamp", DESCENDING)
                .skip(skip)
                .limit(limit)
            )
            
            # Convert ObjectId to string for JSON serialization
            for review in reviews:
                review['_id'] = str(review['_id'])
            
            return reviews
            
        except Exception as e:
            print(f"Error retrieving reviews: {e}")
            return []
    
    def get_reviews_by_sentiment(self, sentiment, limit=100):
        """
        Get reviews filtered by sentiment
        
        Args:
            sentiment: 'Positive', 'Negative', or 'Neutral'
            limit: Maximum number of reviews to return
        
        Returns:
            List of review documents
        """
        if self.db is None:
            return []
        
        try:
            reviews = list(
                self.reviews_collection
                .find({"sentiment": sentiment})
                .sort("timestamp", DESCENDING)
                .limit(limit)
            )
            
            for review in reviews:
                review['_id'] = str(review['_id'])
            
            return reviews
            
        except Exception as e:
            print(f"Error retrieving reviews: {e}")
            return []
    
    def get_reviews_by_date_range(self, start_date, end_date):
        """
        Get reviews within a date range
        
        Args:
            start_date: datetime object
            end_date: datetime object
        
        Returns:
            List of review documents
        """
        if self.db is None:
            return []
        
        try:
            reviews = list(
                self.reviews_collection.find({
                    "timestamp": {
                        "$gte": start_date,
                        "$lte": end_date
                    }
                })
                .sort("timestamp", DESCENDING)
            )
            
            for review in reviews:
                review['_id'] = str(review['_id'])
            
            return reviews
            
        except Exception as e:
            print(f"Error retrieving reviews: {e}")
            return []
    
    def update_review(self, review_id, update_data):
        """
        Update a review document
        
        Args:
            review_id: Document ID
            update_data: Dictionary of fields to update
        
        Returns:
            Number of modified documents
        """
        if self.db is None:
            return 0
        
        try:
            result = self.reviews_collection.update_one(
                {"_id": review_id},
                {"$set": update_data}
            )
            
            return result.modified_count
            
        except Exception as e:
            print(f"Error updating review: {e}")
            return 0
    
    def delete_review(self, review_id):
        """
        Delete a review
        
        Args:
            review_id: Document ID
        
        Returns:
            Number of deleted documents
        """
        if self.db is None:
            return 0
        
        try:
            result = self.reviews_collection.delete_one({"_id": review_id})
            return result.deleted_count
            
        except Exception as e:
            print(f"Error deleting review: {e}")
            return 0
    
    def get_stats(self):
        """
        Get aggregated statistics
        
        Returns:
            Dictionary with statistics
        """
        if self.db is None:
            return {}
        
        try:
            # Total count
            total = self.reviews_collection.count_documents({})
            
            # Sentiment distribution
            pipeline = [
                {
                    "$group": {
                        "_id": "$sentiment",
                        "count": {"$sum": 1},
                        "avg_confidence": {"$avg": "$confidence"}
                    }
                }
            ]
            
            sentiment_stats = list(self.reviews_collection.aggregate(pipeline))
            
            # Average confidence
            avg_confidence_pipeline = [
                {
                    "$group": {
                        "_id": None,
                        "avg_confidence": {"$avg": "$confidence"}
                    }
                }
            ]
            
            avg_conf_result = list(self.reviews_collection.aggregate(avg_confidence_pipeline))
            avg_confidence = avg_conf_result[0]['avg_confidence'] if avg_conf_result else 0
            
            return {
                "total_reviews": total,
                "sentiment_distribution": sentiment_stats,
                "average_confidence": avg_confidence
            }
            
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {}
    
    def get_sentiment_trend(self, days=7):
        """
        Get sentiment trend over time
        
        Args:
            days: Number of days to analyze
        
        Returns:
            List of daily sentiment counts
        """
        if self.db is None:
            return []
        
        try:
            from datetime import timedelta
            
            start_date = datetime.now() - timedelta(days=days)
            
            pipeline = [
                {
                    "$match": {
                        "timestamp": {"$gte": start_date}
                    }
                },
                {
                    "$group": {
                        "_id": {
                            "date": {"$dateToString": {"format": "%Y-%m-%d", "date": "$timestamp"}},
                            "sentiment": "$sentiment"
                        },
                        "count": {"$sum": 1}
                    }
                },
                {
                    "$sort": {"_id.date": 1}
                }
            ]
            
            return list(self.reviews_collection.aggregate(pipeline))
            
        except Exception as e:
            print(f"Error getting sentiment trend: {e}")
            return []
    
    def search_reviews(self, search_text, limit=50):
        """
        Search reviews by text
        
        Args:
            search_text: Text to search for
            limit: Maximum results
        
        Returns:
            List of matching reviews
        """
        if self.db is None:
            return []
        
        try:
            # Create text index if not exists
            try:
                self.reviews_collection.create_index([("review", "text")])
            except:
                pass
            
            reviews = list(
                self.reviews_collection
                .find({"$text": {"$search": search_text}})
                .limit(limit)
            )
            
            for review in reviews:
                review['_id'] = str(review['_id'])
            
            return reviews
            
        except Exception as e:
            print(f"Error searching reviews: {e}")
            return []
    
    def export_to_csv(self, filename='exported_reviews.csv'):
        """
        Export all reviews to CSV
        
        Args:
            filename: Output CSV filename
        
        Returns:
            Success status
        """
        if self.db is None:
            return False
        
        try:
            reviews = self.get_all_reviews(limit=10000)
            
            if reviews:
                df = pd.DataFrame(reviews)
                df.to_csv(filename, index=False)
                print(f"✅ Exported {len(reviews)} reviews to {filename}")
                return True
            else:
                print("No reviews to export")
                return False
                
        except Exception as e:
            print(f"Error exporting reviews: {e}")
            return False
    
    def clear_collection(self):
        """
        Clear all reviews (use with caution!)
        
        Returns:
            Number of deleted documents
        """
        if self.db is None:
            return 0
        
        try:
            result = self.reviews_collection.delete_many({})
            print(f"✅ Deleted {result.deleted_count} reviews")
            return result.deleted_count
            
        except Exception as e:
            print(f"Error clearing collection: {e}")
            return 0
    
    def close_connection(self):
        """
        Close MongoDB connection
        """
        if self.client:
            self.client.close()
            print("✅ MongoDB connection closed")


# Example usage
if __name__ == "__main__":
    # Initialize handler
    handler = MongoDBHandler()
    
    # Test insert
    test_review = {
        'review': 'This is a test review',
        'sentiment': 'Positive',
        'confidence': 0.95
    }
    
    review_id = handler.insert_review(test_review)
    print(f"Inserted review with ID: {review_id}")
    
    # Get stats
    stats = handler.get_stats()
    print(f"\nDatabase stats: {stats}")
    
    # Close connection
    handler.close_connection()