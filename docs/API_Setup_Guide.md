# API Setup Guide for Dataset Creation

This guide helps you set up the necessary API keys for collecting lyrics and metadata for your 100-song dataset.

---

## 🔑 Required API Keys

### 1. **Musixmatch API** (For Lyrics)
**What it does**: Provides lyrics for millions of songs
**Cost**: Free tier available (2,000 API calls/day)

#### Setup Steps:
1. Go to [Musixmatch Developer Portal](https://developer.musixmatch.com/)
2. Sign up for a free account
3. Create a new application
4. Copy your API key
5. Add to your environment: `MUSIXMATCH_API_KEY=your_key_here`

#### Usage Limits:
- Free: 2,000 calls/day
- Paid: Up to 95,000 calls/day

### 2. **Last.fm API** (For Metadata)
**What it does**: Music metadata, tags, and additional song information
**Cost**: Free

#### Setup Steps:
1. Go to [Last.fm API](https://www.last.fm/api)
2. Create account and get API key
3. Add to environment: `LASTFM_API_KEY=your_key_here`

### 3. **Spotify Web API** (For Audio Features)
**What it does**: Audio analysis features (tempo, key, energy, etc.)
**Cost**: Free (no audio downloads, just metadata)

#### Setup Steps:
1. Go to [Spotify for Developers](https://developer.spotify.com/)
2. Create an app
3. Get Client ID and Client Secret
4. Add to environment:
   ```
   SPOTIFY_CLIENT_ID=your_client_id
   SPOTIFY_CLIENT_SECRET=your_client_secret
   ```

---

## 🔧 Setting Up Environment Variables

### Option 1: Create `.env` file
```bash
# Create .env file in project root
cd VLM_Music_Gen
cat > .env << EOF
MUSIXMATCH_API_KEY=your_musixmatch_key_here
LASTFM_API_KEY=your_lastfm_key_here
SPOTIFY_CLIENT_ID=your_spotify_client_id
SPOTIFY_CLIENT_SECRET=your_spotify_client_secret
EOF
```

### Option 2: Export in terminal
```bash
export MUSIXMATCH_API_KEY=your_key_here
export LASTFM_API_KEY=your_key_here
export SPOTIFY_CLIENT_ID=your_id_here
export SPOTIFY_CLIENT_SECRET=your_secret_here
```

### Option 3: Pass as command line arguments
```bash
python scripts/create_dataset.py \
  --musixmatch_key your_key_here \
  --lastfm_key your_key_here \
  --num_songs 100
```

---

## 🚀 Quick Start Dataset Creation

### Step 1: Install Dependencies
```bash
cd VLM_Music_Gen
pip install -r requirements.txt

# Additional libraries for dataset creation
pip install python-dotenv
```

### Step 2: Download Required NLTK Data
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

### Step 3: Run Dataset Creation
```bash
# Basic run (will use academic datasets mainly)
python scripts/create_dataset.py --num_songs 20

# Full run with API keys
python scripts/create_dataset.py \
  --num_songs 100 \
  --musixmatch_key YOUR_KEY \
  --lastfm_key YOUR_KEY \
  --output_dir my_music_dataset
```

---

## 📊 What You'll Get

### Dataset Structure:
```
dataset_100_songs/
├── metadata/
│   ├── songs_catalog.csv           # Complete song list
│   ├── dataset_statistics.json     # Dataset stats
│   └── maestro_metadata.csv       # Source data info
├── raw_data/
│   ├── audio/                      # WAV/MP3 files
│   ├── midi/                       # MIDI files
│   └── lyrics/                     # Lyrics text files
├── processed_features/
│   ├── audio_features/             # MFCC, spectrograms, etc.
│   ├── midi_features/              # Note sequences, chords
│   ├── lyrics_features/            # Sentiment, themes
│   └── visual_features/            # Spectrogram images
└── splits/
    ├── train.json                  # 70 songs
    ├── validation.json             # 15 songs
    └── test.json                   # 15 songs
```

### Features Extracted:
- **Audio**: MFCC, chroma, spectral contrast, tempo, beats
- **MIDI**: Notes, instruments, key signatures, chord progressions
- **Lyrics**: Sentiment, themes, word count, rhyme patterns
- **Visual**: Spectrogram images, mel-spectrograms

---

## 🎯 Legal & Ethical Guidelines

### ✅ What We Use:
- **MAESTRO Dataset**: Google's legally released piano dataset
- **Creative Commons Music**: Properly licensed music
- **Public Domain**: Classical and historical music
- **Academic Datasets**: Research-approved collections

### ❌ What We Avoid:
- Copyrighted music without permission
- YouTube downloads
- Illegal scraping
- Synthetic/fake data

### 📝 Attribution:
All data sources are properly documented in the metadata files with:
- Original source URLs
- License information
- Required attributions
- Usage permissions

---

## 🔍 Troubleshooting

### Common Issues:

**Problem**: "API key not working"
**Solution**: 
- Check key format (no extra spaces)
- Verify API limits not exceeded
- Test with simple API call first

**Problem**: "MIDI files not found"
**Solution**:
- Some songs may not have MIDI versions
- Check MAESTRO dataset downloads
- Verify file paths in metadata

**Problem**: "Out of storage space"
**Solution**:
- Audio files are large (~1-2GB total)
- Use compressed formats where possible
- Clean up temporary files

**Problem**: "Lyrics not found"
**Solution**:
- Not all songs have available lyrics
- Try alternative spellings
- Check API rate limits

---

## 📞 Support

### Need Help?
1. **Check logs**: `dataset_100_songs/dataset_creation.log`
2. **Review metadata**: Check statistics files
3. **Test individual components**: Use notebook examples
4. **Open GitHub issue**: For bug reports

### API Support:
- **Musixmatch**: [Support Portal](https://developer.musixmatch.com/documentation)
- **Last.fm**: [API Documentation](https://www.last.fm/api/intro)
- **Spotify**: [Web API Guide](https://developer.spotify.com/documentation/web-api/)

---

**Ready to create your dataset? Start with the API setup and run the script!** 🎵
