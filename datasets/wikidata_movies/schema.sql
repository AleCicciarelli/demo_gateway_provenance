-- Generic PostgreSQL schema for wikidata_movies.
-- Import the entity tables before the relationship tables.
-- statement_id preserves the originating Wikidata statement node.

CREATE TABLE movies (
    movie_id TEXT PRIMARY KEY,
    title TEXT,
    description TEXT,
    release_date TIMESTAMPTZ,
    duration NUMERIC,
    movies_rownum TEXT UNIQUE NOT NULL
);

CREATE TABLE people (
    person_id TEXT PRIMARY KEY,
    name TEXT,
    description TEXT,
    birth_date TIMESTAMPTZ,
    people_rownum TEXT UNIQUE NOT NULL
);

CREATE TABLE genres (
    genre_id TEXT PRIMARY KEY,
    name TEXT,
    description TEXT,
    genres_rownum TEXT UNIQUE NOT NULL
);

CREATE TABLE countries (
    country_id TEXT PRIMARY KEY,
    name TEXT,
    description TEXT,
    countries_rownum TEXT UNIQUE NOT NULL
);

CREATE TABLE directors (
    movie_id TEXT NOT NULL REFERENCES movies(movie_id),
    person_id TEXT NOT NULL REFERENCES people(person_id),
    statement_id TEXT NOT NULL,
    directors_rownum TEXT PRIMARY KEY
);

CREATE TABLE cast (
    movie_id TEXT NOT NULL REFERENCES movies(movie_id),
    person_id TEXT NOT NULL REFERENCES people(person_id),
    statement_id TEXT NOT NULL,
    cast_rownum TEXT PRIMARY KEY
);

CREATE TABLE movie_genres (
    movie_id TEXT NOT NULL REFERENCES movies(movie_id),
    genre_id TEXT NOT NULL REFERENCES genres(genre_id),
    statement_id TEXT NOT NULL,
    movie_genres_rownum TEXT PRIMARY KEY
);

CREATE TABLE movie_countries (
    movie_id TEXT NOT NULL REFERENCES movies(movie_id),
    country_id TEXT NOT NULL REFERENCES countries(country_id),
    statement_id TEXT NOT NULL,
    movie_countries_rownum TEXT PRIMARY KEY
);

CREATE TABLE person_citizenships (
    person_id TEXT NOT NULL REFERENCES people(person_id),
    country_id TEXT NOT NULL REFERENCES countries(country_id),
    statement_id TEXT NOT NULL,
    person_citizenships_rownum TEXT PRIMARY KEY
);

CREATE INDEX idx_directors_movie ON directors(movie_id);
CREATE INDEX idx_directors_person ON directors(person_id);
CREATE INDEX idx_cast_movie ON cast(movie_id);
CREATE INDEX idx_cast_person ON cast(person_id);
CREATE INDEX idx_movie_genres_movie ON movie_genres(movie_id);
CREATE INDEX idx_movie_genres_genre ON movie_genres(genre_id);
CREATE INDEX idx_movie_countries_movie ON movie_countries(movie_id);
CREATE INDEX idx_movie_countries_country ON movie_countries(country_id);
CREATE INDEX idx_person_citizenships_person ON person_citizenships(person_id);
CREATE INDEX idx_person_citizenships_country ON person_citizenships(country_id);
