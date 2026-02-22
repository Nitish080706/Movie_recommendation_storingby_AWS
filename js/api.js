// ============================================
//  API — HTTP Client for Backend Communication
// ============================================

const API = {
    // Demo mode for auth (login/signup), real data for content
    DEMO_MODE: true,

    // Base request helper
    async request(method, endpoint, body = null) {
        if (this.DEMO_MODE) {
            console.log(`[API] ${method} ${endpoint}`, body || '');
            return this.handleDemo(method, endpoint, body);
        }

        const headers = { 'Content-Type': 'application/json' };
        const token = Auth.getToken();
        if (token) headers['Authorization'] = `Bearer ${token}`;

        try {
            const response = await fetch(`${CONFIG.API_BASE_URL}${endpoint}`, {
                method,
                headers,
                body: body ? JSON.stringify(body) : null
            });

            if (response.status === 401) {
                Auth.logout();
                return null;
            }

            return await response.json();
        } catch (error) {
            console.error(`API Error [${method} ${endpoint}]:`, error);
            return { error: error.message };
        }
    },

    // ---- API Methods ----

    async login(email, password) {
        return this.request('POST', '/login', { email, password });
    },

    async signup(name, email, password) {
        return this.request('POST', '/signup', { name, email, password });
    },

    async getRecommendations(userId) {
        return this.request('GET', `/recommendations?user_id=${userId}`);
    },

    async sendInteraction(userId, movieId, eventType, watchTime = 0) {
        return this.request('POST', '/interact', {
            user_id: userId,
            movie_id: movieId,
            event_type: eventType,
            watch_time: watchTime,
            timestamp: new Date().toISOString()
        });
    },

    async getTasteProfile(userId) {
        return this.request('GET', `/taste-profile?user_id=${userId}`);
    },

    async getExplanation(userId, movieId) {
        return this.request('GET', `/explain?user_id=${userId}&movie_id=${movieId}`);
    },

    // ---- Handler: uses real ML data when available ----

    handleDemo(method, endpoint, body) {
        const movies = getMovies();
        const clusters = getClusters();

        if (endpoint === '/login' || endpoint === '/signup') {
            return {
                success: true,
                token: 'demo_token',
                user: DEMO_USER
            };
        }

        if (endpoint.startsWith('/recommendations')) {
            // Parse userId from query string
            const params = new URLSearchParams(endpoint.split('?')[1]);
            const userId = parseInt(params.get('user_id')) || 1;

            // Get user's recommended movie IDs
            const recIds = getRecommendedMovieIds(userId);

            // Map IDs to movie objects, filling in what we have
            const recMovies = recIds
                .map(id => movies.find(m => m.id === id))
                .filter(Boolean);

            // If we have specific recs, use them; otherwise show all movies shuffled
            const finalMovies = recMovies.length > 0
                ? recMovies
                : [...movies].sort(() => Math.random() - 0.5);

            return {
                recommendations: finalMovies,
                clusters: clusters
            };
        }

        if (endpoint === '/interact') {
            // Log interaction locally
            const interactions = JSON.parse(localStorage.getItem('cineai_interactions') || '[]');
            interactions.push(body);
            localStorage.setItem('cineai_interactions', JSON.stringify(interactions.slice(-100)));
            console.log('📡 Interaction saved locally:', body);
            return { success: true };
        }

        if (endpoint.startsWith('/taste-profile')) {
            // Generate taste profile from real clusters
            const user = Auth.getUser() || DEMO_USER;

            // Build genre stats from all movies
            const genreCount = {};
            movies.forEach(m => {
                if (m.genres) {
                    m.genres.split('|').forEach(g => {
                        genreCount[g] = (genreCount[g] || 0) + 1;
                    });
                }
            });

            // Top genres as percentage
            const total = Object.values(genreCount).reduce((a, b) => a + b, 0);
            const tasteProfile = {};
            Object.entries(genreCount)
                .sort((a, b) => b[1] - a[1])
                .slice(0, 8)
                .forEach(([genre, count]) => {
                    tasteProfile[genre] = Math.round((count / total) * 100 * 2); // Scale up
                });

            return {
                user: { ...user, tasteProfile, topGenres: Object.keys(tasteProfile).slice(0, 4) },
                clusters: clusters
            };
        }

        if (endpoint.startsWith('/explain')) {
            const params = new URLSearchParams(endpoint.split('?')[1]);
            const movieId = parseInt(params.get('movie_id'));
            const movie = movies.find(m => m.id === movieId);
            const cluster = movie ? clusters.find(c => c.id === movie.cluster) : clusters[0];

            return {
                explanation: `"${movie ? movie.title : 'This movie'}" belongs to the "${cluster ? cluster.label.replace(/^.\s/, '') : 'curated'}" cluster. ` +
                    `${cluster ? cluster.description : 'These movies share viewing patterns.'} ` +
                    `Our ALS collaborative filtering model detected that users who enjoy this type of film also rated similar movies highly. ` +
                    `The movie's embedding places it in cluster ${movie ? movie.cluster : '?'} out of ${clusters.length} clusters, ` +
                    `grouped by K-Means clustering on 50-dimensional latent features.`
            };
        }

        return { success: true };
    }
};
