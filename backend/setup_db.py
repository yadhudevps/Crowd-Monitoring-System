import sqlite3
import hashlib


def setup():
    print("Creating database and tables...")

    # Connect to (or create) the database file
    conn = sqlite3.connect('users.db')
    c = conn.cursor()

    # 1. Create Users Table
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT, 
        username TEXT UNIQUE NOT NULL, 
        email TEXT UNIQUE NOT NULL, 
        password TEXT NOT NULL, 
        is_admin BOOLEAN DEFAULT 0, 
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    print("✅ Users table created.")

    # 2. Add admin column if it was an old database
    try:
        c.execute("ALTER TABLE users ADD COLUMN is_admin BOOLEAN DEFAULT 0")
    except sqlite3.OperationalError:
        pass  # Column already exists

    # 3. Create Feedback Table
    c.execute('''CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT, 
        user_id INTEGER, 
        username TEXT, 
        subject TEXT, 
        message TEXT, 
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    print("✅ Feedback table created.")

    # 4. Create Notifications table
    c.execute('''CREATE TABLE IF NOT EXISTS notifications
                         (id INTEGER PRIMARY KEY AUTOINCREMENT, message TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    print("✅ Notification table created.")
    # 5. Create Admin Account
    c.execute("SELECT id FROM users WHERE username = 'admin'")
    if not c.fetchone():
        admin_password_hash = hashlib.sha256('admin'.encode()).hexdigest()
        c.execute("INSERT INTO users (username, email, password, is_admin) VALUES (?, ?, ?, ?)",
                  ('admin', 'admin@crowdvision.com', admin_password_hash, 1))
        print("✅ Admin account created (Username: admin | Password: admin)")
    else:
        print("ℹ️ Admin account already exists.")

    conn.commit()
    conn.close()
    print("🎉 Database setup complete!")


if __name__ == '__main__':
    setup()