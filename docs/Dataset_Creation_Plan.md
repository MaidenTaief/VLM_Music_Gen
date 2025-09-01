# 100-Song Multi-Modal Dataset Creation Plan

**Objective**: Create a comprehensive dataset of 100 songs with Audio, MIDI, Lyrics, and extracted features for training our VLM Music Generation model.

---

## 🎯 Dataset Requirements

### Multi-Modal Data per Song:
1. **Audio Features** 🎵
   - Raw audio file (WAV/MP3)
   - Mel-spectrograms 
   - MFCC features
   - Chroma features
   - Tempo, beat, rhythm
   - Spectral features

2. **MIDI Features** 🎹
   - MIDI file (.mid)
   - Note sequences (pitch, velocity, duration)
   - Instrument separation
   - Chord progressions
   - Key signatures

3. **Lyrics Features** 📝
   - Raw lyrics text
   - Time-synchronized lyrics
   - Sentiment analysis
   - Rhyme patterns
   - Thematic categorization

4. **Visual Features** 📊
   - Spectrogram images
   - Waveform visualizations
   - MIDI piano roll images

---

## 🔍 Legal Data Sources Strategy

### Primary Sources (100% Legal & Ethical):

#### 1. **Academic Datasets** (Recommended)
- **MAESTRO Dataset** (Google) - Piano performances with MIDI+Audio
- **NSynth Dataset** (Google) - 300k musical notes
- **POP909** - 909 pop songs with audio+MIDI+annotations
- **EMOPIA** - 1,087 music clips with emotion labels
- **RWC Music Database** - MIDI files with lyrics

#### 2. **Creative Commons Sources**
- **Free Music Archive (FMA)** - CC-licensed music
- **Musopen** - Public domain classical music
- **CCMixter** - Creative Commons remixes
- **Freesound** - CC audio samples

#### 3. **APIs for Metadata & Lyrics**
- **Musixmatch API** - Lyrics (with proper licensing)
- **Last.fm API** - Music metadata
- **Spotify API** - Track features (no audio download)
- **MusicBrainz API** - Music metadata

### ⚠️ What We WON'T Use:
- ❌ YouTube downloads (copyright issues)
- ❌ Copyrighted music without permission
- ❌ Spotify audio ripping
- ❌ Synthetic/generated data

---

## 📋 Implementation Strategy

### Phase 1: Data Collection (Week 1)

#### Step 1: Download Academic Datasets
```python
# Download MAESTRO dataset
wget https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip

# Download NSynth subset
wget https://storage.googleapis.com/magentadata/datasets/nsynth/nsynth-train.jsonwav.tar.gz

# Download FMA Creative Commons subset
wget https://os.unil.cloud.switch.ch/fma/fma_small.zip
```

#### Step 2: API Setup
```python
# Set up API keys
MUSIXMATCH_API_KEY = "your_key_here"
LASTFM_API_KEY = "your_key_here" 
SPOTIFY_CLIENT_ID = "your_id_here"
SPOTIFY_CLIENT_SECRET = "your_secret_here"
```

#### Step 3: Song Selection Criteria
- **Genres**: Pop, Rock, Jazz, Classical, Electronic (20 songs each)
- **Duration**: 30 seconds to 5 minutes
- **Quality**: High-quality audio (44.1kHz, 16-bit minimum)
- **Completeness**: Must have audio + MIDI + lyrics available

### Phase 2: Feature Extraction Pipeline (Week 1-2)

#### Audio Feature Extraction
```python
import librosa
import numpy as np

def extract_audio_features(audio_path):
    # Load audio
    y, sr = librosa.load(audio_path, sr=22050)
    
    # Extract features
    features = {
        'mfcc': librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13),
        'chroma': librosa.feature.chroma_stft(y=y, sr=sr),
        'spectral_contrast': librosa.feature.spectral_contrast(y=y, sr=sr),
        'tonnetz': librosa.feature.tonnetz(y=y, sr=sr),
        'tempo': librosa.beat.tempo(y=y, sr=sr)[0],
        'beat_times': librosa.beat.beat_track(y=y, sr=sr)[1],
        'mel_spectrogram': librosa.feature.melspectrogram(y=y, sr=sr)
    }
    return features
```

#### MIDI Feature Extraction
```python
import pretty_midi
import music21

def extract_midi_features(midi_path):
    # Load MIDI
    midi_data = pretty_midi.PrettyMIDI(midi_path)
    score = music21.converter.parse(midi_path)
    
    features = {
        'instruments': [inst.name for inst in midi_data.instruments],
        'notes': [],
        'tempo': score.metronomeMarkBoundaries()[0][2].number if score.metronomeMarkBoundaries() else 120,
        'key_signature': str(score.analyze('key')),
        'time_signature': str(score.getTimeSignatures()[0]) if score.getTimeSignatures() else "4/4"
    }
    
    # Extract notes per instrument
    for instrument in midi_data.instruments:
        for note in instrument.notes:
            features['notes'].append({
                'pitch': note.pitch,
                'start': note.start,
                'end': note.end,
                'velocity': note.velocity,
                'instrument': instrument.name
            })
    
    return features
```

#### Lyrics Processing
```python
import requests
import nltk
from textblob import TextBlob

def extract_lyrics_features(lyrics_text):
    # Sentiment analysis
    blob = TextBlob(lyrics_text)
    
    features = {
        'raw_lyrics': lyrics_text,
        'word_count': len(lyrics_text.split()),
        'sentiment_polarity': blob.sentiment.polarity,
        'sentiment_subjectivity': blob.sentiment.subjectivity,
        'rhyme_scheme': analyze_rhyme_scheme(lyrics_text),
        'themes': extract_themes(lyrics_text)
    }
    return features

def get_lyrics_from_api(artist, title):
    """Get lyrics using Musixmatch API"""
    url = f"https://api.musixmatch.com/ws/1.1/matcher.lyrics.get"
    params = {
        'q_artist': artist,
        'q_track': title,
        'apikey': MUSIXMATCH_API_KEY
    }
    response = requests.get(url, params=params)
    return response.json()
```

### Phase 3: Data Organization (Week 2)

#### Dataset Structure
```
dataset_100_songs/
├── metadata/
│   ├── songs_catalog.csv          # Master list with all metadata
│   ├── genre_distribution.json    # Genre breakdown
│   └── data_sources.json         # Source attribution
├── raw_data/
│   ├── audio/                    # Original audio files
│   ├── midi/                     # Original MIDI files  
│   └── lyrics/                   # Raw lyrics text
├── processed_features/
│   ├── audio_features/           # Extracted audio features
│   ├── midi_features/            # Extracted MIDI features
│   ├── lyrics_features/          # Processed lyrics
│   └── visual_features/          # Generated spectrograms
├── synchronized/
│   ├── aligned_data/             # Time-synchronized multi-modal data
│   └── annotations/              # Manual annotations if needed
└── splits/
    ├── train.json               # 70 songs for training
    ├── validation.json          # 15 songs for validation  
    └── test.json               # 15 songs for testing
```

---

## 🛠️ Implementation Code

### Master Data Collection Script
```python
#!/usr/bin/env python3
"""
100-Song Dataset Creator for VLM Music Generation
"""

import os
import json
import pandas as pd
from pathlib import Path
import logging

class MusicDatasetCreator:
    def __init__(self, output_dir="dataset_100_songs"):
        self.output_dir = Path(output_dir)
        self.setup_directories()
        self.setup_logging()
        
    def setup_directories(self):
        """Create directory structure"""
        dirs = [
            "metadata", "raw_data/audio", "raw_data/midi", "raw_data/lyrics",
            "processed_features/audio_features", "processed_features/midi_features",
            "processed_features/lyrics_features", "processed_features/visual_features",
            "synchronized/aligned_data", "synchronized/annotations", "splits"
        ]
        for dir_path in dirs:
            (self.output_dir / dir_path).mkdir(parents=True, exist_ok=True)
    
    def collect_from_maestro(self, num_songs=20):
        """Collect songs from MAESTRO dataset"""
        logging.info("Collecting from MAESTRO dataset...")
        # Implementation here
        
    def collect_from_fma(self, num_songs=30):
        """Collect from Free Music Archive"""
        logging.info("Collecting from FMA...")
        # Implementation here
        
    def collect_from_pop909(self, num_songs=25):
        """Collect from POP909 dataset"""
        logging.info("Collecting from POP909...")
        # Implementation here
        
    def process_all_features(self):
        """Extract features from all collected songs"""
        for song_dir in self.output_dir.glob("raw_data/*/"):
            song_id = song_dir.name
            self.extract_song_features(song_id)
    
    def create_metadata_catalog(self):
        """Create master metadata file"""
        catalog = []
        # Compile all song metadata
        df = pd.DataFrame(catalog)
        df.to_csv(self.output_dir / "metadata/songs_catalog.csv", index=False)
    
    def create_train_val_test_splits(self):
        """Create data splits"""
        # 70-15-15 split
        pass

# Usage
if __name__ == "__main__":
    creator = MusicDatasetCreator()
    creator.collect_from_maestro(20)
    creator.collect_from_fma(30) 
    creator.collect_from_pop909(25)
    # Add other sources to reach 100 songs
    creator.process_all_features()
    creator.create_metadata_catalog()
    creator.create_train_val_test_splits()
```

---

## 📊 Expected Dataset Statistics

### Target Composition:
- **Classical/Piano**: 25 songs (MAESTRO)
- **Pop**: 25 songs (POP909, FMA)
- **Rock**: 20 songs (FMA, Creative Commons)
- **Jazz**: 15 songs (Creative Commons sources)
- **Electronic**: 15 songs (Creative Commons sources)

### Feature Dimensions:
- **Audio**: ~1GB of audio files
- **MIDI**: ~100MB of MIDI files
- **Features**: ~500MB of extracted features
- **Total Dataset Size**: ~2GB

### Quality Metrics:
- ✅ 100% legally sourced
- ✅ Full attribution documented
- ✅ Multi-modal completeness > 95%
- ✅ Audio quality ≥ 44.1kHz, 16-bit
- ✅ Genre diversity maintained

---

## 🔐 Legal Compliance Checklist

### Before Collection:
- [ ] Verify dataset licenses
- [ ] Set up API keys with proper terms
- [ ] Document all data sources
- [ ] Create attribution file

### During Collection:
- [ ] Respect API rate limits
- [ ] Store source URLs and licenses
- [ ] Validate data integrity
- [ ] Monitor storage usage

### After Collection:
- [ ] Create comprehensive documentation
- [ ] Verify all attributions
- [ ] Test dataset completeness
- [ ] Create usage guidelines

---

## 🚀 Next Steps

### Immediate Actions Needed:
1. **API Key Setup**: Get Musixmatch, Last.fm accounts
2. **Storage Setup**: Ensure 5GB+ available space
3. **Download Academic Datasets**: Start with MAESTRO
4. **Test Feature Extraction**: Run on 5 sample songs first

### Timeline:
- **Week 1**: Data collection (50 songs)
- **Week 2**: Feature extraction + remaining 50 songs  
- **Week 3**: Data validation and organization
- **Week 4**: Final dataset preparation and documentation

---

**Ready to start? Let me know which source you'd like to begin with!**
