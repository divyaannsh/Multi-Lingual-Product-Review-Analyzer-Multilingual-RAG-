"""
Mock Review Data Generator for Multi-Lingual Product Review Analyzer
Generates reviews in Hindi, Marathi, and Tamil languages
"""

import random
import pandas as pd
from typing import List, Dict

# Mock reviews in different languages with translations
REVIEWS_DATA = [
    # Hindi Reviews
    {
        "text": "यह रेस्टोरेंट बहुत अच्छा है। खाना बहुत स्वादिष्ट था और सेवा भी उत्कृष्ट थी। मैं निश्चित रूप से वापस आऊंगा।",
        "language": "hindi",
        "sentiment": "positive",
        "rating": 5,
        "translation": "This restaurant is very good. The food was very delicious and the service was also excellent. I will definitely come back."
    },
    {
        "text": "खाने की गुणवत्ता अच्छी नहीं थी। सेवा धीमी थी और कीमतें बहुत अधिक हैं। मुझे निराशा हुई।",
        "language": "hindi",
        "sentiment": "negative",
        "rating": 2,
        "translation": "The food quality was not good. The service was slow and the prices are too high. I was disappointed."
    },
    {
        "text": "सामान्य अनुभव था। खाना ठीक था लेकिन कुछ खास नहीं था। वातावरण अच्छा था।",
        "language": "hindi",
        "sentiment": "neutral",
        "rating": 3,
        "translation": "It was an average experience. The food was okay but nothing special. The atmosphere was good."
    },
    {
        "text": "बहुत बढ़िया अनुभव! पिज्जा गरम और कुरकुरा था। स्टाफ विनम्र और मददगार था।",
        "language": "hindi",
        "sentiment": "positive",
        "rating": 5,
        "translation": "Excellent experience! The pizza was hot and crispy. The staff was polite and helpful."
    },
    {
        "text": "भोजन बहुत देर से आया। वेटर का व्यवहार अच्छा नहीं था। मुझे इस जगह की सिफारिश नहीं करनी चाहिए।",
        "language": "hindi",
        "sentiment": "negative",
        "rating": 1,
        "translation": "Food came very late. Waiter's behavior was not good. I would not recommend this place."
    },
    # Marathi Reviews
    {
        "text": "हे रेस्टॉरंट खूप छान आहे. अन्न खूप चवदार होते आणि सेवा देखील उत्कृष्ट होती. मी नक्की परत येईन.",
        "language": "marathi",
        "sentiment": "positive",
        "rating": 5,
        "translation": "This restaurant is very nice. The food was very tasty and the service was also excellent. I will definitely come back."
    },
    {
        "text": "अन्नाची गुणवत्ता चांगली नव्हती. सेवा मंद होती आणि किंमती खूप जास्त आहेत. मला निराशा झाली.",
        "language": "marathi",
        "sentiment": "negative",
        "rating": 2,
        "translation": "The food quality was not good. The service was slow and the prices are too high. I was disappointed."
    },
    {
        "text": "सामान्य अनुभव होता. अन्न ठीक होते पण काही विशेष नव्हते. वातावरण चांगले होते.",
        "language": "marathi",
        "sentiment": "neutral",
        "rating": 3,
        "translation": "It was an average experience. The food was okay but nothing special. The atmosphere was good."
    },
    {
        "text": "खूप छान अनुभव! पिझ्झा गरम आणि कुरकुरीत होता. कर्मचारी विनम्र आणि मदतनीस होते.",
        "language": "marathi",
        "sentiment": "positive",
        "rating": 5,
        "translation": "Excellent experience! The pizza was hot and crispy. The staff was polite and helpful."
    },
    {
        "text": "अन्न खूप उशिरा आले. वेटरचे वर्तन चांगले नव्हते. मी या जागेची शिफारस करू शकत नाही.",
        "language": "marathi",
        "sentiment": "negative",
        "rating": 1,
        "translation": "Food came very late. Waiter's behavior was not good. I would not recommend this place."
    },
    # Tamil Reviews
    {
        "text": "இந்த உணவகம் மிகவும் நல்லது. உணவு மிகவும் சுவையாக இருந்தது மற்றும் சேவையும் சிறந்ததாக இருந்தது. நான் நிச்சயமாக மீண்டும் வருவேன்.",
        "language": "tamil",
        "sentiment": "positive",
        "rating": 5,
        "translation": "This restaurant is very good. The food was very tasty and the service was also excellent. I will definitely come back."
    },
    {
        "text": "உணவின் தரம் நல்லதாக இல்லை. சேவை மெதுவாக இருந்தது மற்றும் விலைகள் மிக அதிகமாக உள்ளன. நான் ஏமாற்றமடைந்தேன்.",
        "language": "tamil",
        "sentiment": "negative",
        "rating": 2,
        "translation": "The food quality was not good. The service was slow and the prices are too high. I was disappointed."
    },
    {
        "text": "சாதாரண அனுபவம் இருந்தது. உணவு சரியாக இருந்தது ஆனால் சிறப்பு எதுவும் இல்லை. சூழ்நிலை நன்றாக இருந்தது.",
        "language": "tamil",
        "sentiment": "neutral",
        "rating": 3,
        "translation": "It was an average experience. The food was okay but nothing special. The atmosphere was good."
    },
    {
        "text": "மிகவும் சிறந்த அனுபவம்! பீட்சா சூடாகவும் மிருதுவாகவும் இருந்தது. பணியாளர்கள் அன்பாகவும் உதவியாகவும் இருந்தனர்.",
        "language": "tamil",
        "sentiment": "positive",
        "rating": 5,
        "translation": "Excellent experience! The pizza was hot and crispy. The staff was polite and helpful."
    },
    {
        "text": "உணவு மிக தாமதமாக வந்தது. பணியாளரின் நடத்தை நல்லதாக இல்லை. நான் இந்த இடத்தை பரிந்துரைக்க மாட்டேன்.",
        "language": "tamil",
        "sentiment": "negative",
        "rating": 1,
        "translation": "Food came very late. Waiter's behavior was not good. I would not recommend this place."
    },
]

# Extended review variations
EXTENDED_REVIEWS = [
    # More Hindi reviews
    {
        "text": "परिवार के साथ रात का खाना खाया। बच्चों को खाना पसंद आया। मिठाई विशेष रूप से अच्छी थी।",
        "language": "hindi",
        "sentiment": "positive",
        "rating": 4,
        "translation": "Had dinner with family. Kids liked the food. Dessert was especially good."
    },
    {
        "text": "कैफेटेरिया में लंच किया। भोजन ठंडा था और बासी लग रहा था। कभी वापस नहीं जाऊंगा।",
        "language": "hindi",
        "sentiment": "negative",
        "rating": 1,
        "translation": "Had lunch in the cafeteria. Food was cold and seemed stale. Will never go back."
    },
    {
        "text": "डिलीवरी समय पर आई। पैकेजिंग अच्छी थी लेकिन खाने में नमक कम था।",
        "language": "hindi",
        "sentiment": "neutral",
        "rating": 3,
        "translation": "Delivery arrived on time. Packaging was good but food was less salty."
    },
    # More Marathi reviews
    {
        "text": "कुटुंबासह रात्रीचे जेवण केले. मुलांना अन्न आवडले. मिठाई विशेषतः चांगली होती.",
        "language": "marathi",
        "sentiment": "positive",
        "rating": 4,
        "translation": "Had dinner with family. Kids liked the food. Dessert was especially good."
    },
    {
        "text": "कॅफेटेरियामध्ये दुपारचे जेवण केले. अन्न थंड होते आणि बासी वाटले. कधीही परत येणार नाही.",
        "language": "marathi",
        "sentiment": "negative",
        "rating": 1,
        "translation": "Had lunch in the cafeteria. Food was cold and seemed stale. Will never go back."
    },
    {
        "text": "डिलिव्हरी वेळेवर आली. पॅकेजिंग चांगले होते पण अन्नात मीठ कमी होते.",
        "language": "marathi",
        "sentiment": "neutral",
        "rating": 3,
        "translation": "Delivery arrived on time. Packaging was good but food was less salty."
    },
    # More Tamil reviews
    {
        "text": "குடும்பத்துடன் இரவு உணவை சாப்பிட்டோம். குழந்தைகளுக்கு உணவு பிடித்திருந்தது. இனிப்பு குறிப்பாக நன்றாக இருந்தது.",
        "language": "tamil",
        "sentiment": "positive",
        "rating": 4,
        "translation": "Had dinner with family. Kids liked the food. Dessert was especially good."
    },
    {
        "text": "கஃபெடெரியாவில் மதிய உணவை சாப்பிட்டோம். உணவு குளிர்ச்சியாக இருந்தது மற்றும் பழையதாகத் தோன்றியது. மீண்டும் வரமாட்டேன்.",
        "language": "tamil",
        "sentiment": "negative",
        "rating": 1,
        "translation": "Had lunch in the cafeteria. Food was cold and seemed stale. Will never go back."
    },
    {
        "text": "விநியோகம் நேரத்திற்கு வந்தது. பேக்கேஜிங் நன்றாக இருந்தது ஆனால் உணவில் உப்பு குறைவாக இருந்தது.",
        "language": "tamil",
        "sentiment": "neutral",
        "rating": 3,
        "translation": "Delivery arrived on time. Packaging was good but food was less salty."
    },
]


def generate_mock_reviews(num_reviews: int = 50) -> pd.DataFrame:
    """
    Generate a dataset of mock reviews in multiple languages
    
    Args:
        num_reviews: Number of reviews to generate
        
    Returns:
        DataFrame with reviews data
    """
    all_reviews = REVIEWS_DATA + EXTENDED_REVIEWS
    reviews = []
    
    # Repeat and vary the reviews
    for i in range(num_reviews):
        base_review = random.choice(all_reviews)
        
        # Create variation by adding some randomness
        review_entry = {
            "review_id": i + 1,
            "text": base_review["text"],
            "language": base_review["language"],
            "sentiment": base_review["sentiment"],
            "rating": base_review["rating"],
            "translation": base_review["translation"],
            "product": random.choice(["Restaurant", "Cafe", "Food Delivery", "Dine-in"]),
        }
        reviews.append(review_entry)
    
    return pd.DataFrame(reviews)


def save_reviews_to_csv(df: pd.DataFrame, filename: str = "reviews_data.csv"):
    """Save reviews DataFrame to CSV file"""
    df.to_csv(filename, index=False, encoding='utf-8')
    print(f"Saved {len(df)} reviews to {filename}")


if __name__ == "__main__":
    # Generate and save mock reviews
    reviews_df = generate_mock_reviews(num_reviews=100)
    save_reviews_to_csv(reviews_df, "reviews_data.csv")
    print(f"\nGenerated {len(reviews_df)} reviews:")
    print(reviews_df.groupby(['language', 'sentiment']).size())

