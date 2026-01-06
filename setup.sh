#!/bin/bash

# RAG Application Setup Script

set -e

echo "======================================="
echo "RAG Document Search - Setup Script"
echo "======================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if PostgreSQL is installed
check_postgres() {
    echo "Checking PostgreSQL installation..."
    if command -v psql &> /dev/null; then
        echo -e "${GREEN}✓ PostgreSQL is installed${NC}"
        psql --version
        return 0
    else
        echo -e "${YELLOW}⚠ PostgreSQL is not installed${NC}"
        return 1
    fi
}

# Install PostgreSQL
install_postgres() {
    echo -e "${YELLOW}Installing PostgreSQL...${NC}"

    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        if command -v apt-get &> /dev/null; then
            # Debian/Ubuntu
            sudo apt-get update
            sudo apt-get install -y postgresql postgresql-contrib
        elif command -v yum &> /dev/null; then
            # RHEL/CentOS
            sudo yum install -y postgresql-server postgresql-contrib
            sudo postgresql-setup initdb
        fi

        # Start PostgreSQL
        sudo systemctl start postgresql
        sudo systemctl enable postgresql

    elif [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        if command -v brew &> /dev/null; then
            brew install postgresql@15
            brew services start postgresql@15
        else
            echo -e "${RED}✗ Homebrew is required for macOS installation${NC}"
            exit 1
        fi
    else
        echo -e "${RED}✗ Unsupported operating system${NC}"
        exit 1
    fi

    echo -e "${GREEN}✓ PostgreSQL installed successfully${NC}"
}

# Setup database
setup_database() {
    echo ""
    echo "Setting up database..."

    # Read credentials from .env
    if [ -f .env ]; then
        source .env
    else
        DB_NAME="rag_documents"
        DB_USER="postgres"
        DB_PASSWORD="postgres123"
    fi

    echo "Database: $DB_NAME"
    echo "User: $DB_USER"

    # Create database (as postgres user)
    sudo -u postgres psql -c "CREATE DATABASE $DB_NAME;" 2>/dev/null || echo "Database already exists"
    sudo -u postgres psql -c "CREATE USER $DB_USER WITH PASSWORD '$DB_PASSWORD';" 2>/dev/null || echo "User already exists"
    sudo -u postgres psql -c "GRANT ALL PRIVILEGES ON DATABASE $DB_NAME TO $DB_USER;" 2>/dev/null

    echo -e "${GREEN}✓ Database setup complete${NC}"
}

# Check Python
check_python() {
    echo ""
    echo "Checking Python installation..."
    if command -v python3 &> /dev/null; then
        echo -e "${GREEN}✓ Python is installed${NC}"
        python3 --version
    else
        echo -e "${RED}✗ Python 3 is not installed${NC}"
        echo "Please install Python 3.11 or higher"
        exit 1
    fi
}

# Setup virtual environment
setup_venv() {
    echo ""
    echo "Setting up Python virtual environment..."

    if [ ! -d "venv" ]; then
        python3 -m venv venv
        echo -e "${GREEN}✓ Virtual environment created${NC}"
    else
        echo -e "${YELLOW}⚠ Virtual environment already exists${NC}"
    fi

    # Activate virtual environment
    source venv/bin/activate

    # Install dependencies
    echo "Installing Python dependencies..."
    pip install --upgrade pip
    pip install -r requirements.txt

    echo -e "${GREEN}✓ Dependencies installed${NC}"
}

# Check Ollama
check_ollama() {
    echo ""
    echo "Checking Ollama connection..."

    if [ -f .env ]; then
        source .env
    else
        OLLAMA_HOST="192.168.86.41:11434"
    fi

    echo "Ollama host: $OLLAMA_HOST"

    if curl -s http://$OLLAMA_HOST/api/tags > /dev/null; then
        echo -e "${GREEN}✓ Ollama is accessible${NC}"
        echo "Available models:"
        curl -s http://$OLLAMA_HOST/api/tags | python3 -m json.tool | grep "name"
    else
        echo -e "${YELLOW}⚠ Cannot connect to Ollama at $OLLAMA_HOST${NC}"
        echo "Please ensure Ollama is running"
    fi
}

# Create necessary directories
create_directories() {
    echo ""
    echo "Creating application directories..."
    mkdir -p documents uploads
    echo -e "${GREEN}✓ Directories created${NC}"
}

# Main setup flow
main() {
    echo ""
    echo "Choose setup option:"
    echo "1) Full setup (install PostgreSQL + Python deps)"
    echo "2) Python dependencies only"
    echo "3) Database setup only"
    echo "4) Check dependencies"
    read -p "Enter option (1-4): " option

    case $option in
        1)
            check_python
            if ! check_postgres; then
                install_postgres
            fi
            setup_database
            setup_venv
            create_directories
            check_ollama
            ;;
        2)
            check_python
            setup_venv
            create_directories
            ;;
        3)
            if ! check_postgres; then
                echo -e "${RED}✗ PostgreSQL is not installed${NC}"
                read -p "Install PostgreSQL? (y/n): " install
                if [[ $install == "y" ]]; then
                    install_postgres
                fi
            fi
            setup_database
            ;;
        4)
            check_python
            check_postgres
            check_ollama
            ;;
        *)
            echo -e "${RED}Invalid option${NC}"
            exit 1
            ;;
    esac

    echo ""
    echo "======================================="
    echo -e "${GREEN}Setup complete!${NC}"
    echo "======================================="
    echo ""
    echo "To run the application:"
    echo "  1. Activate virtual environment: source venv/bin/activate"
    echo "  2. Run the app: python app.py"
    echo "  3. Open browser: http://localhost:5000"
    echo ""
    echo "Or use Docker:"
    echo "  docker-compose up -d"
    echo ""
}

# Run main function
main
