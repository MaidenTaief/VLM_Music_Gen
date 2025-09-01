#!/usr/bin/env python3
"""
100-Song Multi-Modal Dataset Creator for VLM Music Generation

This script creates a comprehensive dataset with:
- Audio files (WAV/MP3)
- MIDI files  
- Lyrics text
- Extracted features (audio, MIDI, lyrics, visual)

Usage:
    python scripts/create_dataset.py --num_songs 100 --output_dir dataset_100_songs
"""

import os
import sys
import json
import pandas as pd
import argparse
import logging
import requests
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Audio processing
try:
    import librosa
    import soundfile as sf
except ImportError:
    print("❌ Missing audio libraries. Install: pip install librosa soundfile")
    sys.exit(1)

# MIDI processing  
try:
    import pretty_midi
    import music21
    import mido
except ImportError:
    print("❌ Missing MIDI libraries. Install: pip install pretty_midi music21 mido")
    sys.exit(1)

# Text processing
try:
    import nltk
    from textblob import TextBlob
except ImportError:
    print("❌ Missing text libraries. Install: pip install nltk textblob")
    sys.exit(1)

# Image processing
try:
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
except ImportError:
    print("❌ Missing image libraries. Install: pip install matplotlib pillow numpy")
    sys.exit(1)


class MusicDatasetCreator:
    """Main class for creating the 100-song dataset"""
    
    def __init__(self, output_dir: str = "dataset_100_songs"):
        self.output_dir = Path(output_dir)
        self.songs_collected = 0
        self.target_songs = 100
        
        # API configurations (to be set by user)
        self.api_keys = {
            'musixmatch': None,
            'lastfm': None,
            'spotify_client_id': None,
            'spotify_client_secret': None
        }
        
        self.setup_directories()
        self.setup_logging()
        self.song_catalog = []
        
    def setup_directories(self):
        """Create the complete directory structure"""
        dirs = [
            "metadata",
            "raw_data/audio",
            "raw_data/midi", 
            "raw_data/lyrics",
            "processed_features/audio_features",
            "processed_features/midi_features",
            "processed_features/lyrics_features", 
            "processed_features/visual_features",
            "synchronized/aligned_data",
            "synchronized/annotations",
            "splits"
        ]
        
        for dir_path in dirs:
            (self.output_dir / dir_path).mkdir(parents=True, exist_ok=True)
            
        logging.info(f"📁 Created directory structure in {self.output_dir}")
    
    def setup_logging(self):
        """Configure logging"""
        log_file = self.output_dir / "dataset_creation.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    
    def set_api_keys(self, api_keys: Dict[str, str]):
        """Set API keys for data collection"""
        self.api_keys.update(api_keys)
        logging.info("🔑 API keys configured")
    
    def download_maestro_dataset(self, num_songs: int = 25) -> List[Dict]:
        """Download and process MAESTRO dataset songs"""
        logging.info(f"🎹 Downloading MAESTRO dataset ({num_songs} songs)...")
        
        # MAESTRO download URLs
        maestro_url = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-metadata.csv"
        
        try:
            # Download metadata
            response = requests.get(maestro_url)
            metadata_path = self.output_dir / "metadata/maestro_metadata.csv"
            
            with open(metadata_path, 'wb') as f:
                f.write(response.content)
            
            # Read metadata
            df = pd.read_csv(metadata_path)
            selected_songs = df.head(num_songs)
            
            maestro_songs = []
            for idx, row in selected_songs.iterrows():
                song_info = {
                    'id': f"maestro_{idx:03d}",
                    'title': row.get('canonical_title', f"MAESTRO_Song_{idx}"),
                    'artist': row.get('canonical_composer', 'Various'),
                    'genre': 'Classical',
                    'source': 'MAESTRO',
                    'audio_file': row.get('audio_filename', ''),
                    'midi_file': row.get('midi_filename', ''),
                    'duration': row.get('duration', 0),
                    'year': row.get('year', 2024)
                }
                maestro_songs.append(song_info)
                
            logging.info(f"✅ Processed {len(maestro_songs)} MAESTRO songs")
            return maestro_songs
            
        except Exception as e:
            logging.error(f"❌ Error downloading MAESTRO: {e}")
            return []
    
    def download_fma_subset(self, num_songs: int = 30) -> List[Dict]:
        """Download Free Music Archive Creative Commons subset"""
        logging.info(f"🎵 Downloading FMA subset ({num_songs} songs)...")
        
        # Note: This is a placeholder - actual implementation would use FMA API
        # For now, we'll create a structure for manual addition
        
        fma_songs = []
        for i in range(min(num_songs, 10)):  # Limit to 10 for demo
            song_info = {
                'id': f"fma_{i:03d}",
                'title': f"FMA_Song_{i}",
                'artist': f"Artist_{i}",
                'genre': ['Pop', 'Rock', 'Electronic'][i % 3],
                'source': 'FMA_CC',
                'license': 'Creative Commons',
                'audio_file': f"fma_song_{i}.mp3",
                'duration': 180 + (i * 10),  # Vary duration
                'year': 2020 + (i % 4)
            }
            fma_songs.append(song_info)
        
        logging.info(f"✅ Prepared {len(fma_songs)} FMA songs structure")
        return fma_songs
    
    def extract_audio_features(self, audio_path: Path, song_id: str) -> Dict:
        """Extract comprehensive audio features"""
        try:
            # Load audio
            y, sr = librosa.load(audio_path, sr=22050)
            
            # Extract features
            features = {
                'song_id': song_id,
                'sample_rate': sr,
                'duration': len(y) / sr,
                
                # Spectral features
                'mfcc': librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).tolist(),
                'chroma': librosa.feature.chroma_stft(y=y, sr=sr).tolist(),
                'spectral_contrast': librosa.feature.spectral_contrast(y=y, sr=sr).tolist(),
                'tonnetz': librosa.feature.tonnetz(y=y, sr=sr).tolist(),
                'zero_crossing_rate': librosa.feature.zero_crossing_rate(y).tolist(),
                'spectral_rolloff': librosa.feature.spectral_rolloff(y=y, sr=sr).tolist(),
                
                # Rhythm features
                'tempo': float(librosa.beat.tempo(y=y, sr=sr)[0]),
                'beat_times': librosa.beat.beat_track(y=y, sr=sr)[1].tolist(),
                
                # Mel spectrogram
                'mel_spectrogram': librosa.feature.melspectrogram(y=y, sr=sr).tolist()
            }
            
            # Save features
            features_path = self.output_dir / f"processed_features/audio_features/{song_id}_audio.json"
            with open(features_path, 'w') as f:
                json.dump(features, f, indent=2)
            
            logging.info(f"🎵 Extracted audio features for {song_id}")
            return features
            
        except Exception as e:
            logging.error(f"❌ Error extracting audio features for {song_id}: {e}")
            return {}
    
    def extract_midi_features(self, midi_path: Path, song_id: str) -> Dict:
        """Extract comprehensive MIDI features"""
        try:
            # Load MIDI with pretty_midi
            midi_data = pretty_midi.PrettyMIDI(str(midi_path))
            
            # Load with music21 for analysis
            score = music21.converter.parse(str(midi_path))
            
            features = {
                'song_id': song_id,
                'total_time': midi_data.get_end_time(),
                'tempo_changes': [[change.time, change.tempo] for change in midi_data.tempo_changes],
                'time_signature_changes': [[ts.time, ts.numerator, ts.denominator] 
                                         for ts in midi_data.time_signature_changes],
                'key_signature_changes': [[ks.time, ks.key_number] 
                                        for ks in midi_data.key_signature_changes],
                
                # Instrument information
                'instruments': [],
                'notes_per_instrument': {},
                
                # Music theory analysis
                'estimated_key': str(score.analyze('key')) if score else 'Unknown',
                'estimated_time_signature': str(score.getTimeSignatures()[0]) if score and score.getTimeSignatures() else '4/4'
            }
            
            # Extract notes per instrument
            for i, instrument in enumerate(midi_data.instruments):
                inst_name = instrument.name or f"Instrument_{i}"
                features['instruments'].append({
                    'name': inst_name,
                    'program': instrument.program,
                    'is_drum': instrument.is_drum,
                    'notes_count': len(instrument.notes)
                })
                
                # Extract note information
                notes = []
                for note in instrument.notes[:100]:  # Limit to first 100 notes per instrument
                    notes.append({
                        'pitch': note.pitch,
                        'start': note.start,
                        'end': note.end,
                        'velocity': note.velocity
                    })
                
                features['notes_per_instrument'][inst_name] = notes
            
            # Save features
            features_path = self.output_dir / f"processed_features/midi_features/{song_id}_midi.json"
            with open(features_path, 'w') as f:
                json.dump(features, f, indent=2)
            
            logging.info(f"🎹 Extracted MIDI features for {song_id}")
            return features
            
        except Exception as e:
            logging.error(f"❌ Error extracting MIDI features for {song_id}: {e}")
            return {}
    
    def extract_lyrics_features(self, lyrics_text: str, song_id: str) -> Dict:
        """Extract and analyze lyrics features"""
        try:
            if not lyrics_text.strip():
                return {'song_id': song_id, 'has_lyrics': False}
            
            # Basic text analysis
            blob = TextBlob(lyrics_text)
            words = lyrics_text.split()
            
            features = {
                'song_id': song_id,
                'has_lyrics': True,
                'raw_lyrics': lyrics_text,
                'word_count': len(words),
                'character_count': len(lyrics_text),
                'line_count': len(lyrics_text.split('\n')),
                
                # Sentiment analysis
                'sentiment_polarity': blob.sentiment.polarity,
                'sentiment_subjectivity': blob.sentiment.subjectivity,
                
                # Language features
                'unique_words': len(set(word.lower() for word in words)),
                'avg_word_length': np.mean([len(word) for word in words]),
                
                # Simple thematic analysis (basic keywords)
                'themes': self.extract_themes(lyrics_text)
            }
            
            # Save features
            features_path = self.output_dir / f"processed_features/lyrics_features/{song_id}_lyrics.json"
            with open(features_path, 'w') as f:
                json.dump(features, f, indent=2)
            
            logging.info(f"📝 Extracted lyrics features for {song_id}")
            return features
            
        except Exception as e:
            logging.error(f"❌ Error extracting lyrics features for {song_id}: {e}")
            return {}
    
    def extract_themes(self, lyrics: str) -> List[str]:
        """Simple thematic analysis of lyrics"""
        theme_keywords = {
            'love': ['love', 'heart', 'romance', 'kiss', 'together'],
            'sadness': ['sad', 'cry', 'tears', 'lonely', 'pain'],
            'happiness': ['happy', 'joy', 'smile', 'celebrate', 'fun'],
            'party': ['party', 'dance', 'night', 'club', 'music'],
            'nature': ['sun', 'moon', 'sky', 'ocean', 'mountain']
        }
        
        lyrics_lower = lyrics.lower()
        detected_themes = []
        
        for theme, keywords in theme_keywords.items():
            if any(keyword in lyrics_lower for keyword in keywords):
                detected_themes.append(theme)
        
        return detected_themes
    
    def create_visual_features(self, audio_path: Path, song_id: str) -> Dict:
        """Create visual representations (spectrograms, waveforms)"""
        try:
            y, sr = librosa.load(audio_path, sr=22050)
            
            # Generate mel spectrogram
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Save spectrogram as image
            plt.figure(figsize=(10, 6))
            librosa.display.specshow(mel_spec_db, sr=sr, x_axis='time', y_axis='mel')
            plt.colorbar(format='%+2.0f dB')
            plt.title(f'Mel Spectrogram - {song_id}')
            
            spec_image_path = self.output_dir / f"processed_features/visual_features/{song_id}_spectrogram.png"
            plt.savefig(spec_image_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            # Convert spectrogram to image array for ML
            # Normalize to 0-255 range
            spec_normalized = ((mel_spec_db - mel_spec_db.min()) / 
                             (mel_spec_db.max() - mel_spec_db.min()) * 255).astype(np.uint8)
            
            visual_features = {
                'song_id': song_id,
                'spectrogram_shape': spec_normalized.shape,
                'spectrogram_path': str(spec_image_path),
                'spectrogram_array': spec_normalized.tolist()
            }
            
            # Save visual features
            visual_path = self.output_dir / f"processed_features/visual_features/{song_id}_visual.json"
            with open(visual_path, 'w') as f:
                json.dump(visual_features, f, indent=2)
            
            logging.info(f"📊 Created visual features for {song_id}")
            return visual_features
            
        except Exception as e:
            logging.error(f"❌ Error creating visual features for {song_id}: {e}")
            return {}
    
    def get_lyrics_from_musixmatch(self, artist: str, title: str) -> Optional[str]:
        """Fetch lyrics using Musixmatch API"""
        if not self.api_keys['musixmatch']:
            logging.warning("⚠️ Musixmatch API key not set, skipping lyrics")
            return None
        
        try:
            url = "https://api.musixmatch.com/ws/1.1/matcher.lyrics.get"
            params = {
                'q_artist': artist,
                'q_track': title,
                'apikey': self.api_keys['musixmatch']
            }
            
            response = requests.get(url, params=params)
            data = response.json()
            
            if data['message']['header']['status_code'] == 200:
                lyrics = data['message']['body']['lyrics']['lyrics_body']
                return lyrics
            else:
                logging.warning(f"⚠️ No lyrics found for {artist} - {title}")
                return None
                
        except Exception as e:
            logging.error(f"❌ Error fetching lyrics: {e}")
            return None
    
    def process_song(self, song_info: Dict) -> bool:
        """Process a single song through the complete pipeline"""
        song_id = song_info['id']
        logging.info(f"🎶 Processing song: {song_id}")
        
        try:
            # Paths
            audio_path = self.output_dir / f"raw_data/audio/{song_id}.wav"
            midi_path = self.output_dir / f"raw_data/midi/{song_id}.mid"
            lyrics_path = self.output_dir / f"raw_data/lyrics/{song_id}.txt"
            
            # Check if files exist (they should be downloaded/prepared beforehand)
            if not audio_path.exists():
                logging.warning(f"⚠️ Audio file missing for {song_id}")
                return False
            
            # Extract audio features
            audio_features = self.extract_audio_features(audio_path, song_id)
            
            # Extract MIDI features if available
            midi_features = {}
            if midi_path.exists():
                midi_features = self.extract_midi_features(midi_path, song_id)
            else:
                logging.warning(f"⚠️ MIDI file missing for {song_id}")
            
            # Process lyrics
            lyrics_text = ""
            if lyrics_path.exists():
                with open(lyrics_path, 'r', encoding='utf-8') as f:
                    lyrics_text = f.read()
            else:
                # Try to fetch from API
                lyrics_text = self.get_lyrics_from_musixmatch(
                    song_info.get('artist', ''), 
                    song_info.get('title', '')
                ) or ""
                
                # Save lyrics if found
                if lyrics_text:
                    with open(lyrics_path, 'w', encoding='utf-8') as f:
                        f.write(lyrics_text)
            
            lyrics_features = self.extract_lyrics_features(lyrics_text, song_id)
            
            # Create visual features
            visual_features = self.create_visual_features(audio_path, song_id)
            
            # Update song info with processing status
            song_info.update({
                'processed': True,
                'has_audio': bool(audio_features),
                'has_midi': bool(midi_features),
                'has_lyrics': bool(lyrics_text),
                'has_visual': bool(visual_features)
            })
            
            self.song_catalog.append(song_info)
            self.songs_collected += 1
            
            logging.info(f"✅ Successfully processed {song_id} ({self.songs_collected}/{self.target_songs})")
            return True
            
        except Exception as e:
            logging.error(f"❌ Error processing {song_id}: {e}")
            return False
    
    def create_dataset_splits(self):
        """Create train/validation/test splits"""
        total_songs = len(self.song_catalog)
        
        # Shuffle and split
        import random
        random.shuffle(self.song_catalog)
        
        train_size = int(0.7 * total_songs)
        val_size = int(0.15 * total_songs)
        
        splits = {
            'train': self.song_catalog[:train_size],
            'validation': self.song_catalog[train_size:train_size + val_size],
            'test': self.song_catalog[train_size + val_size:]
        }
        
        # Save splits
        for split_name, songs in splits.items():
            split_path = self.output_dir / f"splits/{split_name}.json"
            with open(split_path, 'w') as f:
                json.dump(songs, f, indent=2)
        
        logging.info(f"📊 Created dataset splits: Train={len(splits['train'])}, "
                    f"Val={len(splits['validation'])}, Test={len(splits['test'])}")
    
    def create_metadata_catalog(self):
        """Create comprehensive metadata catalog"""
        # Main catalog
        catalog_path = self.output_dir / "metadata/songs_catalog.csv"
        df = pd.DataFrame(self.song_catalog)
        df.to_csv(catalog_path, index=False)
        
        # Statistics
        stats = {
            'total_songs': len(self.song_catalog),
            'songs_with_audio': sum(1 for s in self.song_catalog if s.get('has_audio', False)),
            'songs_with_midi': sum(1 for s in self.song_catalog if s.get('has_midi', False)),
            'songs_with_lyrics': sum(1 for s in self.song_catalog if s.get('has_lyrics', False)),
            'songs_with_visual': sum(1 for s in self.song_catalog if s.get('has_visual', False)),
            'genre_distribution': {},
            'source_distribution': {},
            'creation_date': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Genre and source distributions
        for song in self.song_catalog:
            genre = song.get('genre', 'Unknown')
            source = song.get('source', 'Unknown')
            stats['genre_distribution'][genre] = stats['genre_distribution'].get(genre, 0) + 1
            stats['source_distribution'][source] = stats['source_distribution'].get(source, 0) + 1
        
        # Save statistics
        stats_path = self.output_dir / "metadata/dataset_statistics.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logging.info(f"📊 Created metadata catalog with {stats['total_songs']} songs")
    
    def run_full_pipeline(self, target_songs: int = 100):
        """Run the complete dataset creation pipeline"""
        logging.info(f"🚀 Starting dataset creation for {target_songs} songs")
        
        self.target_songs = target_songs
        
        # Step 1: Collect song metadata from various sources
        all_songs = []
        
        # Academic datasets
        all_songs.extend(self.download_maestro_dataset(25))
        all_songs.extend(self.download_fma_subset(30))
        
        # TODO: Add more sources to reach target_songs
        # all_songs.extend(self.download_pop909_subset(25))
        # all_songs.extend(self.download_creative_commons_songs(20))
        
        logging.info(f"📋 Collected metadata for {len(all_songs)} songs")
        
        # Step 2: Process each song
        for song_info in all_songs[:target_songs]:
            self.process_song(song_info)
        
        # Step 3: Create final dataset structure
        self.create_dataset_splits()
        self.create_metadata_catalog()
        
        logging.info(f"🎉 Dataset creation completed! {self.songs_collected} songs processed")
        logging.info(f"📁 Dataset saved in: {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Create 100-song multi-modal dataset')
    parser.add_argument('--num_songs', type=int, default=100, help='Number of songs to collect')
    parser.add_argument('--output_dir', type=str, default='dataset_100_songs', help='Output directory')
    parser.add_argument('--musixmatch_key', type=str, help='Musixmatch API key')
    parser.add_argument('--lastfm_key', type=str, help='Last.fm API key')
    
    args = parser.parse_args()
    
    # Create dataset creator
    creator = MusicDatasetCreator(args.output_dir)
    
    # Set API keys if provided
    api_keys = {}
    if args.musixmatch_key:
        api_keys['musixmatch'] = args.musixmatch_key
    if args.lastfm_key:
        api_keys['lastfm'] = args.lastfm_key
    
    if api_keys:
        creator.set_api_keys(api_keys)
    
    # Run the pipeline
    try:
        creator.run_full_pipeline(args.num_songs)
        print(f"\n🎉 Success! Dataset created in {args.output_dir}")
        print(f"📊 Check the metadata folder for statistics and catalog")
        print(f"🎵 Ready to train your VLM Music Generation model!")
        
    except KeyboardInterrupt:
        print("\n⏹️ Dataset creation interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during dataset creation: {e}")
        logging.error(f"Fatal error: {e}")


if __name__ == '__main__':
    main()
