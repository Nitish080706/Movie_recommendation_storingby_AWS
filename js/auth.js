// ============================================
//  AUTH — JWT Authentication Module
// ============================================

const Auth = {
    TOKEN_KEY: 'movie_rec_jwt',
    USER_KEY: 'movie_rec_user',

    // Save JWT token
    saveToken(token) {
        localStorage.setItem(this.TOKEN_KEY, token);
    },

    // Get JWT token
    getToken() {
        return localStorage.getItem(this.TOKEN_KEY);
    },

    // Remove JWT token
    removeToken() {
        localStorage.removeItem(this.TOKEN_KEY);
        localStorage.removeItem(this.USER_KEY);
    },

    // Save user data
    saveUser(user) {
        localStorage.setItem(this.USER_KEY, JSON.stringify(user));
    },

    // Get user data
    getUser() {
        const data = localStorage.getItem(this.USER_KEY);
        return data ? JSON.parse(data) : null;
    },

    // Check if user is logged in
    isLoggedIn() {
        const token = this.getToken();
        if (!token) return false;

        // Check if token is expired (basic JWT decode)
        try {
            const payload = JSON.parse(atob(token.split('.')[1]));
            return payload.exp * 1000 > Date.now();
        } catch {
            // For demo mode, if token is 'demo_token', consider logged in
            return token === 'demo_token';
        }
    },

    // Redirect to login if not authenticated
    requireAuth() {
        if (!this.isLoggedIn()) {
            window.location.href = 'index.html';
            return false;
        }
        return true;
    },

    // Logout
    logout() {
        this.removeToken();
        window.location.href = 'index.html';
    },

    // Demo login (used until backend is connected)
    demoLogin(email, password) {
        // Simulate login
        this.saveToken('demo_token');
        this.saveUser(DEMO_USER);
        return { success: true, user: DEMO_USER };
    }
};
