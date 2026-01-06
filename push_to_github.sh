#!/bin/bash

# Script to push RAG Application to GitHub
# Run this script on your local machine or in an environment with git credentials configured

echo "======================================="
echo "Pushing RAG App to GitHub"
echo "======================================="
echo ""

# Check if we're in the right directory
if [ ! -d ".git" ]; then
    echo "Error: Not in a git repository"
    echo "Please run this script from the project root directory"
    exit 1
fi

# Show current status
echo "Current repository status:"
git status
echo ""

# Show commits
echo "Commits to push:"
git log --oneline -5
echo ""

# Try to push
echo "Attempting to push to GitHub..."
git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "======================================="
    echo "✓ Successfully pushed to GitHub!"
    echo "======================================="
    echo ""
    echo "View your repository at:"
    echo "https://github.com/abhinavasr/RagApp"
else
    echo ""
    echo "======================================="
    echo "Push failed - Authentication required"
    echo "======================================="
    echo ""
    echo "Options to authenticate:"
    echo ""
    echo "1. Create a Personal Access Token (PAT):"
    echo "   - Go to https://github.com/settings/tokens"
    echo "   - Generate new token (classic)"
    echo "   - Select 'repo' scope"
    echo "   - Copy the token"
    echo ""
    echo "2. Then push with:"
    echo "   git push https://abhinavasr:<YOUR_TOKEN>@github.com/abhinavasr/RagApp.git main"
    echo ""
    echo "3. Or use SSH:"
    echo "   git remote set-url origin git@github.com:abhinavasr/RagApp.git"
    echo "   git push -u origin main"
    echo ""
fi
