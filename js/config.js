// ============================================
//  CONFIG — AI Movie Recommendation System
// ============================================

const CONFIG = {
    // AWS API Gateway Invoke URL
    API_BASE_URL: 'https://wed41zkqe5.execute-api.ap-south-1.amazonaws.com/prod',

    // S3 Bucket
    S3_BUCKET: 'nitish-ai-project-2026',

    // TMDB Image Base URL (for movie posters)
    IMAGE_BASE: 'https://image.tmdb.org/t/p/w500',

    // Fallback poster (inline SVG — no external dependency)
    FALLBACK_POSTER: "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='450' fill='%231a1a2e'%3E%3Crect width='300' height='450'/%3E%3Ctext x='150' y='210' fill='%23e94560' font-size='16' text-anchor='middle' font-family='sans-serif'%3E🎬 No Poster%3C/text%3E%3Ctext x='150' y='240' fill='%23666' font-size='12' text-anchor='middle' font-family='sans-serif'%3EImage unavailable%3C/text%3E%3C/svg%3E",

    // Interaction event types
    EVENTS: {
        CLICK: 'click',
        WATCH: 'watch',
        SEARCH: 'search',
        WATCHLIST: 'watchlist',
        RATE: 'rate'
    }
};

// ============================================
//  DATA SOURCE — Uses real ML data if loaded
// ============================================

// Use real data from data.js if available, otherwise fall back to demo
function getMovies() {
    return (typeof REAL_DATA_LOADED !== 'undefined' && REAL_DATA_LOADED)
        ? REAL_MOVIES
        : DEMO_MOVIES;
}

function getClusters() {
    return (typeof REAL_DATA_LOADED !== 'undefined' && REAL_DATA_LOADED)
        ? REAL_CLUSTERS
        : DEMO_CLUSTERS;
}

function getRecommendedMovieIds(userId) {
    if (typeof USER_RECOMMENDATIONS !== 'undefined' && USER_RECOMMENDATIONS[userId]) {
        return USER_RECOMMENDATIONS[userId];
    }
    // If no specific user recs, return all movie IDs
    return getMovies().map(m => m.id);
}

// ============================================
//  DEMO DATA — Fallback when data.js is missing
// ============================================

const DEMO_MOVIES = [
    { id: 1, title: "Inception", year: 2010, rating: 8.8, genre: "Sci-Fi", runtime: "148 min", poster: "https://image.tmdb.org/t/p/w500/oYuLEt3zVCKq57qu2F8dT7NIa6f.jpg", backdrop: "https://image.tmdb.org/t/p/original/8ZTVqvKDQ8emSGUEMjsS4yHAwrp.jpg", description: "A thief who steals corporate secrets through dream-sharing technology is given the inverse task of planting an idea into the mind of a C.E.O.", cluster: 1 },
    { id: 2, title: "Interstellar", year: 2014, rating: 8.6, genre: "Sci-Fi", runtime: "169 min", poster: "https://image.tmdb.org/t/p/w500/gEU2QniE6E77NI6lCU6MxlNBvIx.jpg", backdrop: "https://image.tmdb.org/t/p/original/xJHokMbljvjADYdit5fK1DVfjko.jpg", description: "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.", cluster: 1 },
    { id: 3, title: "The Matrix", year: 1999, rating: 8.7, genre: "Sci-Fi", runtime: "136 min", poster: "https://image.tmdb.org/t/p/w500/f89U3ADr1oiB1s9GkdPOEpXUk5H.jpg", backdrop: "https://image.tmdb.org/t/p/original/fNG7i7RqMErkcqhohV2a6cV1Ehy.jpg", description: "When a beautiful stranger leads computer hacker Neo to a forbidding underworld, he discovers the shocking truth.", cluster: 1 },
    { id: 5, title: "The Shawshank Redemption", year: 1994, rating: 9.3, genre: "Drama", runtime: "142 min", poster: "https://image.tmdb.org/t/p/w500/9cjIGRiQI4apvfhEuTCKq2FOCZF.jpg", backdrop: "https://image.tmdb.org/t/p/original/kXfqcdQKsToO0OUXHcrrNCHDBzO.jpg", description: "Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency.", cluster: 2 },
    { id: 9, title: "Mad Max: Fury Road", year: 2015, rating: 8.1, genre: "Action", runtime: "120 min", poster: "https://image.tmdb.org/t/p/w500/8tZYtuWezp8JbcsvHYO0O46tFBO.jpg", backdrop: "https://image.tmdb.org/t/p/original/nlCHUWjY9XWbuEUQauCBgnY8wmK.jpg", description: "In a post-apocalyptic wasteland, a woman rebels against a tyrannical ruler in search for her homeland.", cluster: 3 },
    { id: 11, title: "The Dark Knight", year: 2008, rating: 9.0, genre: "Action", runtime: "152 min", poster: "https://image.tmdb.org/t/p/w500/qJ2tW6WMUDux911kpUpLmRV6fxt.jpg", backdrop: "https://image.tmdb.org/t/p/original/hkBaDkMWbLaf8B1lsWsKX7Ew3Xq.jpg", description: "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests.", cluster: 3 }
];

const DEMO_CLUSTERS = [
    { id: 1, label: "🧠 Mind-Bending Sci-Fi", description: "Philosophical narratives with stunning visuals", color: "#6c5ce7" },
    { id: 2, label: "🎭 Emotional Drama", description: "Deep character studies exploring the human condition", color: "#e17055" },
    { id: 3, label: "💥 High-Intensity Action", description: "Adrenaline-fueled adventures with spectacular set pieces", color: "#e94560" }
];

const DEMO_USER = {
    id: 1,
    name: "Nitish",
    email: "nitish@example.com",
    avatar: null,
    watched: [],
    watchlist: [],
    ratings: {},
    topGenres: ["Drama", "Action", "Comedy", "Thriller"],
    tasteProfile: {
        "Drama": 85,
        "Action": 70,
        "Comedy": 60,
        "Thriller": 55,
        "Sci-Fi": 45,
        "Animation": 35,
        "Horror": 25,
        "Romance": 20
    },
    tasteSummary: "You gravitate towards gripping dramas and high-energy action films. Your viewing patterns show a preference for character-driven narratives with complex storytelling. Movies with strong emotional depth and philosophical undertones consistently rank high in your watch history."
};
