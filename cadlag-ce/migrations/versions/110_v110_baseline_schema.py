# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Cadlag v1.1.0 baseline schema: all 27 tables with their indexes, triggers and checks.

Revision ID: 110
Revises:
Create Date: 2026-12-09
"""

# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "110"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create all 27 Cadlag v1.1.0 tables, indexes, and triggers.

    Table creation order respects FK dependencies:
    1.  risk_profiles
    2.  strategy_versions (validated_bindings_id FK deferred to step 25)
    3.  model_artifacts
    4.  model_signatures
    5.  Integrity triggers (after both strategy_versions and model_artifacts exist)
    6.  datasets
    7.  dataset_versions
    8.  feature_set_definitions
    9.  feature_set_versions
    9a. source_snapshots, label_set_definitions, label_set_versions
        (validation_reports.label_set_version_id references label_set_versions)
    10. experiments
    11. experiment_metrics
    12. experiment_artifacts
    13. audit_events
    14. config_overrides
    15. pipeline_runs
    16. pipeline_stage_logs
    17. live_deployments
    18. live_sessions
    19. live_session_heartbeats
    20. backtest_results
    21. orders
    22. fills
    23. validation_reports  (after live_sessions + backtest_results)
    24. predictions
    25. ALTER TABLE strategy_versions — deferred FK → backtest_results
    """
    conn = op.get_bind()

    # ─── 1. Risk Policy Manager ────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE risk_profiles (
            id                  UUID PRIMARY KEY DEFAULT uuidv7(),
            name                TEXT NOT NULL,
            version             INTEGER NOT NULL DEFAULT 1,
            max_drawdown        DOUBLE PRECISION NOT NULL DEFAULT 0.15,
            max_position_count  INTEGER NOT NULL DEFAULT 10,
            max_exposure_symbol DOUBLE PRECISION NOT NULL DEFAULT 0.25,
            sizing_method       TEXT NOT NULL DEFAULT 'fixed_fractional',
            risk_per_trade      DOUBLE PRECISION NOT NULL DEFAULT 0.02,
            max_daily_loss      DOUBLE PRECISION DEFAULT 0.05,
            max_consec_losses   INTEGER DEFAULT 5,
            fill_sim_config     JSONB,
            custom_rules        JSONB,
            is_active           BOOLEAN NOT NULL DEFAULT true,
            created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_rp_active ON risk_profiles(is_active)"))

    # ─── 2. Strategy Registry ──────────────────────────────────────────────
    # validated_bindings_id is a plain UUID column here;
    # deferred FK → backtest_results added at step 25.
    conn.execute(
        sa.text("""
        CREATE TABLE strategy_versions (
            id                      UUID PRIMARY KEY DEFAULT uuidv7(),
            strategy_name           TEXT NOT NULL,
            version_tag             TEXT NOT NULL,
            model_versions          TEXT[] NOT NULL,
            status                  TEXT NOT NULL DEFAULT 'REGISTERED'
                CHECK (status IN ('REGISTERED','TESTING','VALIDATED','PAPER_TRADING','LIVE','RETIRED')),
            risk_profile_id         UUID REFERENCES risk_profiles(id),
            symbol                  TEXT NOT NULL,
            timeframes              INTEGER[] NOT NULL,
            data_source_requirements JSONB NOT NULL,
            selected_params         JSONB,
            allocation              JSONB,
            initial_cash            DOUBLE PRECISION DEFAULT 5000,
            expected_output_schema  JSONB,
            validated_bindings_id   UUID,
            adapter_class           TEXT NOT NULL DEFAULT 'ThresholdStrategyAdapter',
            metadata                JSONB,
            created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
            params_revision         INTEGER NOT NULL DEFAULT 0
                CONSTRAINT strategy_versions_params_revision_check CHECK (params_revision >= 0),
            UNIQUE(strategy_name, version_tag)
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_sv_status ON strategy_versions(status)"))
    conn.execute(sa.text("CREATE INDEX idx_sv_name ON strategy_versions(strategy_name)"))

    # ─── 3. Model Registry ────────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE model_artifacts (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            version_tag     TEXT NOT NULL UNIQUE,
            framework       TEXT NOT NULL
                CHECK (framework IN ('tensorflow','pytorch','quantitative')),
            model_path      TEXT NOT NULL,
            model_file      TEXT,
            status          TEXT NOT NULL DEFAULT 'REGISTERED'
                CHECK (status IN ('REGISTERED','VALIDATING','VALIDATED','DEPLOYED','RETIRED')),
            feature_hash    TEXT NOT NULL,
            model_hash      TEXT,
            config_json     JSONB NOT NULL,
            latest_metrics  JSONB,
            has_signature   BOOLEAN NOT NULL DEFAULT false,
            metadata        JSONB,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_ma_status ON model_artifacts(status)"))
    conn.execute(sa.text("CREATE INDEX idx_ma_feature_hash ON model_artifacts(feature_hash)"))

    conn.execute(
        sa.text(
            "CREATE INDEX idx_model_label_versions ON model_artifacts "
            "USING GIN ((config_json -> 'training_label_set_version_ids'))"
        )
    )

    # ─── 4. Model Signatures ──────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE model_signatures (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            model_id        UUID NOT NULL REFERENCES model_artifacts(id) ON DELETE CASCADE UNIQUE,
            input_schema    JSONB NOT NULL,
            output_schema   JSONB NOT NULL,
            compatible_adapters TEXT[],
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )

    # ─── 5. Strategy ↔ Model Referential Integrity Triggers ──────────────
    # Trigger 1: Verify every model_versions[] entry resolves to an existing
    # model_artifacts row on INSERT/UPDATE of strategy_versions.
    conn.execute(
        sa.text("""
        CREATE OR REPLACE FUNCTION trg_validate_model_versions()
        RETURNS TRIGGER AS $$
        DECLARE
            tag TEXT;
        BEGIN
            FOREACH tag IN ARRAY NEW.model_versions LOOP
                IF NOT EXISTS (
                    SELECT 1 FROM model_artifacts WHERE version_tag = tag
                ) THEN
                    RAISE EXCEPTION USING
                        MESSAGE = 'model_versions entry "' || tag || '" does not match any model_artifacts.version_tag',
                        ERRCODE = 'foreign_key_violation';
                END IF;
            END LOOP;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
    """)
    )

    conn.execute(
        sa.text("""
        CREATE TRIGGER validate_model_versions
            BEFORE INSERT OR UPDATE OF model_versions ON strategy_versions
            FOR EACH ROW
            EXECUTE FUNCTION trg_validate_model_versions()
    """)
    )

    # Trigger 2: Block model RETIRED transition when non-RETIRED strategies
    # still reference the model tag via model_versions TEXT[].
    conn.execute(
        sa.text("""
        CREATE OR REPLACE FUNCTION trg_block_retired_model_referenced()
        RETURNS TRIGGER AS $$
        DECLARE
            ref RECORD;
        BEGIN
            IF NEW.status = 'RETIRED' AND OLD.status <> 'RETIRED' THEN
                FOR ref IN
                    SELECT id, strategy_name, version_tag AS sv_tag
                    FROM strategy_versions
                    WHERE NEW.version_tag = ANY(model_versions)
                      AND status NOT IN ('RETIRED')
                LOOP
                    RAISE EXCEPTION USING
                        MESSAGE = 'Cannot retire model "' || NEW.version_tag || '" — strategy_versions "' || ref.strategy_name || '.' || ref.sv_tag || '" still references it. Retire or unbind the strategy first.',
                        ERRCODE = 'foreign_key_violation';
                END LOOP;
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
    """)
    )

    conn.execute(
        sa.text("""
        CREATE TRIGGER block_retired_model_referenced
            BEFORE UPDATE OF status ON model_artifacts
            FOR EACH ROW
            EXECUTE FUNCTION trg_block_retired_model_referenced()
    """)
    )

    # ─── 6. Dataset Registry ──────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE datasets (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            name            TEXT NOT NULL UNIQUE,
            symbol          TEXT NOT NULL,
            interval        TEXT,
            data_type       TEXT NOT NULL
                CHECK (data_type IN ('ohlcv','tick','quote','order_book_l2','news_sentiment','options_surface')),
            schema_json     JSONB,
            description     TEXT,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE NULLS NOT DISTINCT (symbol, interval, data_type)
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_ds_symbol ON datasets(symbol)"))

    # ─── 7. Dataset Versions ──────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE dataset_versions (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            dataset_id      UUID NOT NULL REFERENCES datasets(id),
            version_tag     TEXT NOT NULL,
            status          TEXT NOT NULL DEFAULT 'FROZEN'
                CHECK (status IN ('FROZEN','ARCHIVED')),
            start_date      DATE NOT NULL,
            end_date        DATE NOT NULL,
            row_count       BIGINT NOT NULL,
            content_hash    TEXT NOT NULL,
            storage_uri     TEXT NOT NULL,
            dataset_type    TEXT NOT NULL
                CHECK (dataset_type IN ('ohlcv','tick','quote','order_book_l2','news_sentiment','options_surface')),
            source_providers TEXT[] NOT NULL
                CHECK (source_providers <@ ARRAY['mt5','ibkr','phantom','csv','api']::TEXT[]),
            ingestion_ref   TEXT,
            metadata        JSONB,
            frozen_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE(dataset_id, version_tag)
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_dv_dataset ON dataset_versions(dataset_id)"))
    conn.execute(sa.text("CREATE INDEX idx_dv_status ON dataset_versions(status)"))
    conn.execute(sa.text("CREATE INDEX idx_dv_hash ON dataset_versions(content_hash)"))

    # ─── Dataset Ingestions ─────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE dataset_ingestions (
            id               UUID PRIMARY KEY DEFAULT uuidv7(),
            dataset_id       UUID NOT NULL REFERENCES datasets(id),
            ingestion_ref    TEXT NOT NULL UNIQUE,
            status           TEXT NOT NULL DEFAULT 'PENDING'
                CHECK (status IN ('PENDING','COMPLETED','FAILED')),
            source           TEXT NOT NULL CHECK (source IN ('broker','csv','parquet','api')),
            source_id        TEXT NOT NULL,
            symbol           TEXT NOT NULL,
            interval         TEXT,
            data_type        TEXT NOT NULL
                CHECK (data_type IN ('ohlcv','tick','quote','order_book_l2','news_sentiment','options_surface')),
            source_providers TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[]
                CHECK (source_providers <@ ARRAY['mt5','ibkr','phantom','csv','api']::TEXT[]),
            requested_start  DATE,
            requested_end    DATE,
            rows_ingested    BIGINT,
            questdb_rows     BIGINT,
            parquet_rows     BIGINT,
            error_detail     TEXT,
            metadata         JSONB,
            created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
            completed_at     TIMESTAMPTZ,
            on_existing       TEXT NOT NULL DEFAULT 'keep'
                CHECK (on_existing IN ('keep','replace')),
            replace_start     TIMESTAMPTZ,
            replace_end       TIMESTAMPTZ,
            value_conflicts   BIGINT,
            replaced          BIGINT,
            unchanged         BIGINT,
            removed           BIGINT,
            inserted          BIGINT,
            prior_content_uri TEXT,
            CONSTRAINT dataset_ingestions_replace_range_check CHECK (
                (on_existing = 'keep' AND replace_start IS NULL AND replace_end IS NULL)
                OR (on_existing = 'replace' AND replace_start IS NOT NULL AND replace_end IS NOT NULL
                    AND requested_start IS NULL AND requested_end IS NULL)
            )
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_di_dataset ON dataset_ingestions(dataset_id)"))
    conn.execute(sa.text("CREATE INDEX idx_di_status ON dataset_ingestions(status)"))

    # ─── 8. Feature Set Definitions ───────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE feature_set_definitions (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            name            TEXT NOT NULL UNIQUE,
            description     TEXT,
            feature_config  JSONB NOT NULL,
            feature_lookback INTEGER NOT NULL DEFAULT 0,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )

    # ─── 9. Feature Set Versions ──────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE feature_set_versions (
            id                  UUID PRIMARY KEY DEFAULT uuidv7(),
            definition_id       UUID NOT NULL REFERENCES feature_set_definitions(id),
            dataset_version_id  UUID NOT NULL REFERENCES dataset_versions(id),
            version_tag         TEXT NOT NULL,
            status              TEXT NOT NULL DEFAULT 'PENDING'
                CHECK (status IN ('PENDING','MATERIALIZING','MATERIALIZED','STALE','FAILED','ARCHIVED')),
            feature_schema      JSONB,
            row_count           BIGINT,
            content_hash        TEXT,
            storage_uri         TEXT,
            materialized_at     TIMESTAMPTZ,
            metadata            JSONB,
            created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE(definition_id, version_tag)
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_fsv_definition ON feature_set_versions(definition_id)"))
    conn.execute(sa.text("CREATE INDEX idx_fsv_dataset ON feature_set_versions(dataset_version_id)"))
    conn.execute(sa.text("CREATE INDEX idx_fsv_status ON feature_set_versions(status)"))

    # ─── 9a. Label Registry ───────────────────────────────────────────────
    # Created before validation_reports, whose label_set_version_id references label_set_versions.

    conn.execute(
        sa.text("""
        CREATE TABLE source_snapshots (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            kind            TEXT NOT NULL
                CHECK (kind IN ('label_builder')),
            import_path     TEXT NOT NULL,
            version         TEXT NOT NULL,
            source_sha256   TEXT NOT NULL,
            source_text     TEXT NOT NULL,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE(import_path, version)
        )
    """)
    )

    conn.execute(
        sa.text("""
        CREATE TABLE label_set_definitions (
            id                  UUID PRIMARY KEY DEFAULT uuidv7(),
            name                TEXT NOT NULL UNIQUE,
            label_config        JSONB NOT NULL,
            builder_version     TEXT NOT NULL,
            label_schema        JSONB NOT NULL,
            spec_hash           TEXT NOT NULL,
            source_snapshot_id  UUID REFERENCES source_snapshots(id),
            created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )

    conn.execute(
        sa.text("""
        CREATE TABLE label_set_versions (
            id                      UUID PRIMARY KEY DEFAULT uuidv7(),
            definition_id           UUID NOT NULL REFERENCES label_set_definitions(id),
            feature_set_version_id  UUID NOT NULL REFERENCES feature_set_versions(id),
            version_tag             TEXT NOT NULL,
            status                  TEXT NOT NULL DEFAULT 'PENDING'
                CHECK (status IN ('PENDING','MATERIALIZING','MATERIALIZED','STALE','FAILED','ARCHIVED')),
            row_count               BIGINT,
            sample_count            BIGINT,
            content_hash            TEXT,
            storage_uri             TEXT,
            materialized_at         TIMESTAMPTZ,
            metadata                JSONB,
            created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE(definition_id, version_tag)
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_lsv_definition ON label_set_versions(definition_id)"))
    conn.execute(sa.text("CREATE INDEX idx_lsv_feature_set_version ON label_set_versions(feature_set_version_id)"))
    conn.execute(sa.text("CREATE INDEX idx_lsv_status ON label_set_versions(status)"))

    # ─── 10. Experiment Tracker ───────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE experiments (
            id                      UUID PRIMARY KEY DEFAULT uuidv7(),
            name                    TEXT NOT NULL,
            model_version           TEXT,
            dataset_version_id      UUID REFERENCES dataset_versions(id),
            feature_set_version_id  UUID REFERENCES feature_set_versions(id),
            hyperparams             JSONB NOT NULL,
            status                  TEXT NOT NULL DEFAULT 'RUNNING'
                CHECK (status IN ('RUNNING','COMPLETED','FAILED')),
            started_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
            completed_at            TIMESTAMPTZ,
            metadata                JSONB
        )
    """)
    )

    # ─── 11. Experiment Metrics ───────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE experiment_metrics (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            experiment_id   UUID REFERENCES experiments(id) ON DELETE CASCADE,
            epoch           INTEGER NOT NULL,
            metric_name     TEXT NOT NULL,
            metric_value    DOUBLE PRECISION NOT NULL,
            logged_at       TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_em_exp ON experiment_metrics(experiment_id, epoch)"))

    # ─── 12. Experiment Artifacts ─────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE experiment_artifacts (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            experiment_id   UUID REFERENCES experiments(id) ON DELETE CASCADE,
            artifact_type   TEXT NOT NULL,
            artifact_path   TEXT NOT NULL,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )

    # ─── 13. Audit Log ────────────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE audit_events (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            entity_type     TEXT NOT NULL,
            entity_id       TEXT NOT NULL,
            action          TEXT NOT NULL,
            actor           TEXT NOT NULL DEFAULT 'system',
            old_value       JSONB,
            new_value       JSONB,
            metadata        JSONB,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_ae_entity ON audit_events(entity_type, entity_id)"))
    conn.execute(sa.text("CREATE INDEX idx_ae_time ON audit_events(created_at)"))

    # ─── 14. Config Service ───────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE config_overrides (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            key_path        TEXT NOT NULL UNIQUE,
            value           JSONB NOT NULL,
            updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )

    # ─── 15. Pipeline Runs ────────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE pipeline_runs (
            id                      UUID PRIMARY KEY DEFAULT uuidv7(),
            pipeline_type           TEXT NOT NULL DEFAULT 'validation'
                CHECK (pipeline_type IN ('validation','training','prediction_materialization')),
            parent_run_id           UUID REFERENCES pipeline_runs(id),
            model_version_id        UUID REFERENCES model_artifacts(id),
            strategy_version_id     UUID REFERENCES strategy_versions(id),
            dataset_version_id      UUID REFERENCES dataset_versions(id),
            feature_set_version_id  UUID REFERENCES feature_set_versions(id),
            status                  TEXT NOT NULL DEFAULT 'PENDING'
                CHECK (status IN ('PENDING','RUNNING','COMPLETED','FAILED','CANCELLED')),
            config_json             JSONB,
            result_json             JSONB,
            error                   TEXT,
            started_at              TIMESTAMPTZ,
            completed_at            TIMESTAMPTZ,
            created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_pr_status ON pipeline_runs(status)"))
    conn.execute(sa.text("CREATE INDEX idx_pr_type ON pipeline_runs(pipeline_type)"))

    # ─── 16. Pipeline Stage Logs ──────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE pipeline_stage_logs (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            run_id          UUID NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
            stage_name      TEXT NOT NULL,
            stage_order     INTEGER NOT NULL,
            status          TEXT NOT NULL DEFAULT 'PENDING'
                CHECK (status IN ('PENDING','RUNNING','COMPLETED','FAILED','SKIPPED')),
            input_json      JSONB,
            output_json     JSONB,
            error_message   TEXT,
            started_at      TIMESTAMPTZ,
            completed_at    TIMESTAMPTZ
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_psl_run ON pipeline_stage_logs(run_id)"))

    # ─── 17. Live Deployments ─────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE live_deployments (
            id                  UUID PRIMARY KEY DEFAULT uuidv7(),
            deployment_type     TEXT NOT NULL DEFAULT 'live'
                CHECK (deployment_type IN ('live','paper')),
            broker              TEXT NOT NULL,
            status              TEXT NOT NULL DEFAULT 'STARTING'
                CHECK (status IN ('STARTING','RUNNING','STOPPING','STOPPED','ERROR')),
            config_json         JSONB,
            started_at          TIMESTAMPTZ,
            stopped_at          TIMESTAMPTZ,
            created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )

    # ─── 18. Live Sessions ────────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE live_sessions (
            id                  UUID PRIMARY KEY DEFAULT uuidv7(),
            deployment_id       UUID REFERENCES live_deployments(id),
            chain_id            TEXT,
            strategy_version_id UUID NOT NULL REFERENCES strategy_versions(id),
            broker              TEXT NOT NULL,
            symbol              TEXT NOT NULL,
            status              TEXT NOT NULL DEFAULT 'STARTING'
                CHECK (status IN ('STARTING','RUNNING','PAUSED','STOPPING','STOPPED','ERROR')),
            config_json         JSONB,
            started_at          TIMESTAMPTZ,
            stopped_at          TIMESTAMPTZ,
            created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )

    # ─── 19. Live Session Heartbeats ──────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE live_session_heartbeats (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            session_id      UUID NOT NULL REFERENCES live_sessions(id) ON DELETE CASCADE,
            heartbeat_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            equity          DOUBLE PRECISION,
            open_positions  INTEGER,
            metadata        JSONB
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_lsh_session ON live_session_heartbeats(session_id)"))

    # ─── 20. Backtest Results ─────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE backtest_results (
            -- Repository-assigned persisted result identity.
            run_id                  UUID PRIMARY KEY DEFAULT uuidv7(),
            strategy_version_id     UUID REFERENCES strategy_versions(id),
            model_version_ids       TEXT[],
            dataset_version_id      UUID REFERENCES dataset_versions(id),
            feature_set_version_id  UUID REFERENCES feature_set_versions(id),
            risk_profile_id         UUID REFERENCES risk_profiles(id),
            bindings_json           JSONB,
            mode                    TEXT NOT NULL,
            symbol                  TEXT NOT NULL,
            interval                TEXT,
            start_date              TIMESTAMPTZ NOT NULL,
            end_date                TIMESTAMPTZ NOT NULL,
            initial_cash            DOUBLE PRECISION,
            total_pnl               DOUBLE PRECISION,
            total_return            DOUBLE PRECISION,
            sharpe_ratio            DOUBLE PRECISION,
            max_drawdown            DOUBLE PRECISION,
            win_rate                DOUBLE PRECISION,
            total_trades            INTEGER,
            profit_factor           DOUBLE PRECISION,
            trading_statistics      JSONB,
            artifact_uri            TEXT,
            artifact_manifest       JSONB,
            sweep_metadata          JSONB,
            run_settings            JSONB,
            -- Sweep projection columns mirror sweep_metadata for indexed
            -- parent listing, rank sorting, replacement, and deletion.
            -- Non-sweep rows keep these NULL; sweep rows must populate them.
            sweep_parent_run_id     UUID,
            sweep_combo_id          TEXT,
            sweep_rank              INTEGER,
            optimizer_target        TEXT,
            use_platform_portfolio  BOOLEAN NOT NULL DEFAULT FALSE,
            duration_seconds        DOUBLE PRECISION,
            created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT ck_backtest_results_mode
                CHECK (mode IN ('simulation','research','sweep','backtrader')),
            CONSTRAINT ck_backtest_results_sweep_projection
                CHECK (
                    (
                        mode = 'sweep'
                        AND sweep_metadata IS NOT NULL
                        AND sweep_parent_run_id IS NOT NULL
                        AND sweep_parent_run_id <> run_id
                        AND sweep_combo_id IS NOT NULL
                        AND sweep_rank IS NOT NULL
                        AND sweep_rank > 0
                        AND optimizer_target IS NOT NULL
                    )
                    OR
                    (
                        mode <> 'sweep'
                        AND sweep_metadata IS NULL
                        AND sweep_parent_run_id IS NULL
                        AND sweep_combo_id IS NULL
                        AND sweep_rank IS NULL
                        AND optimizer_target IS NULL
                    )
                )
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_btr_created ON backtest_results(created_at DESC)"))
    conn.execute(
        sa.text("CREATE INDEX idx_btr_strategy_created ON backtest_results(strategy_version_id, created_at DESC)")
    )
    conn.execute(sa.text("CREATE INDEX idx_btr_mode_created ON backtest_results(mode, created_at DESC)"))
    conn.execute(
        sa.text("""
        CREATE INDEX idx_btr_sweep_parent_rank
            ON backtest_results(sweep_parent_run_id, sweep_rank)
            WHERE mode = 'sweep'
    """)
    )
    conn.execute(
        sa.text("""
        CREATE INDEX idx_btr_sweep_parent_created
            ON backtest_results(sweep_parent_run_id, created_at DESC)
            WHERE mode = 'sweep'
    """)
    )
    conn.execute(
        sa.text("""
        CREATE INDEX idx_btr_sweep_strategy_parent
            ON backtest_results(strategy_version_id, sweep_parent_run_id, created_at DESC)
            WHERE mode = 'sweep'
    """)
    )
    conn.execute(
        sa.text("""
        CREATE UNIQUE INDEX uq_btr_sweep_parent_combo
            ON backtest_results(sweep_parent_run_id, sweep_combo_id)
            WHERE mode = 'sweep'
    """)
    )
    conn.execute(
        sa.text("""
        CREATE UNIQUE INDEX uq_btr_sweep_parent_rank
            ON backtest_results(sweep_parent_run_id, sweep_rank)
            WHERE mode = 'sweep'
    """)
    )

    # ─── 21. Orders ───────────────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE orders (
            id                  UUID PRIMARY KEY DEFAULT uuidv7(),
            session_id          UUID NOT NULL REFERENCES live_sessions(id) ON DELETE CASCADE,
            strategy_version_id UUID NOT NULL REFERENCES strategy_versions(id),
            chain_id            TEXT,
            symbol              TEXT NOT NULL,
            direction           TEXT NOT NULL,
            quantity            DOUBLE PRECISION NOT NULL,
            order_type          TEXT NOT NULL,
            price               DOUBLE PRECISION,
            stop_loss           DOUBLE PRECISION,
            client_order_id     TEXT UNIQUE,
            broker_order_id     TEXT,
            magic_number        BIGINT,
            status              TEXT NOT NULL DEFAULT 'PENDING'
                CHECK (status IN ('PENDING','SUBMITTED','PARTIALLY_FILLED','FILLED','CANCELLED','REJECTED','EXPIRED')),
            tag                 TEXT NOT NULL,
            created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )

    # ─── 22. Fills ────────────────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE fills (
            id              UUID PRIMARY KEY DEFAULT uuidv7(),
            order_id        UUID NOT NULL REFERENCES orders(id),
            broker_fill_id  TEXT,
            fill_price      DOUBLE PRECISION NOT NULL,
            fill_size       DOUBLE PRECISION NOT NULL,
            commission      DOUBLE PRECISION DEFAULT 0,
            slippage        DOUBLE PRECISION DEFAULT 0,
            filled_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (order_id, broker_fill_id)
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_fills_order ON fills(order_id)"))

    # ─── 23. Validation Reports ───────────────────────────────────────────
    # Created after live_sessions and backtest_results to satisfy FKs.
    conn.execute(
        sa.text("""
        CREATE TABLE validation_reports (
            id                      UUID PRIMARY KEY DEFAULT uuidv7(),
            model_version_id        UUID REFERENCES model_artifacts(id),
            report_type             TEXT NOT NULL
                CHECK (report_type IN ('PREDICTIVE','TRADING','BENCHMARK','PAPER')),
            report_subtype          TEXT,
            accuracy                DOUBLE PRECISION,
            f1_score                DOUBLE PRECISION,
            precision_score         DOUBLE PRECISION,
            recall_score            DOUBLE PRECISION,
            auc_roc                 DOUBLE PRECISION,
            r_squared               DOUBLE PRECISION,
            mae                     DOUBLE PRECISION,
            rmse                    DOUBLE PRECISION,
            sharpe_ratio            DOUBLE PRECISION,
            sortino_ratio           DOUBLE PRECISION,
            calmar_ratio            DOUBLE PRECISION,
            max_drawdown            DOUBLE PRECISION,
            win_rate                DOUBLE PRECISION,
            profit_factor           DOUBLE PRECISION,
            total_trades            INTEGER,
            sqn                     DOUBLE PRECISION,
            total_return            DOUBLE PRECISION,
            dataset_version_id      UUID REFERENCES dataset_versions(id),
            feature_set_version_id  UUID REFERENCES feature_set_versions(id),
            strategy_version_id     UUID REFERENCES strategy_versions(id),
            backtest_run_id         TEXT,
            session_id              UUID REFERENCES live_sessions(id),
            duration_seconds        DOUBLE PRECISION,
            pass_fail               TEXT NOT NULL DEFAULT 'PENDING'
                CHECK (pass_fail IN ('PENDING','PASS','FAIL','CONDITIONAL')),
            gate_details            JSONB,
            leakage_findings        JSONB,
            drift_findings          JSONB,
            promotion_eligible      BOOLEAN NOT NULL DEFAULT false,
            metadata                JSONB,
            created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
            label_set_version_id    UUID REFERENCES label_set_versions(id)
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_vr_model ON validation_reports(model_version_id)"))
    conn.execute(sa.text("CREATE INDEX idx_vr_type ON validation_reports(report_type)"))
    conn.execute(sa.text("CREATE INDEX idx_vr_pass_fail ON validation_reports(pass_fail)"))

    # ─── 24. Predictions Cache ────────────────────────────────────────────
    conn.execute(
        sa.text("""
        CREATE TABLE predictions (
            id                      UUID PRIMARY KEY DEFAULT uuidv7(),
            model_version_id        UUID NOT NULL REFERENCES model_artifacts(id),
            dataset_version_id      UUID NOT NULL REFERENCES dataset_versions(id),
            feature_set_version_id  UUID NOT NULL REFERENCES feature_set_versions(id),
            timestamp               TIMESTAMPTZ NOT NULL,
            output_type             TEXT NOT NULL
                CHECK (output_type IN ('classification', 'regression', 'multi_output')),
            output                  JSONB NOT NULL,
            confidence              DOUBLE PRECISION NOT NULL,
            created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    )
    conn.execute(
        sa.text("""
        CREATE UNIQUE INDEX idx_predictions_unique ON predictions(
            model_version_id,
            dataset_version_id,
            feature_set_version_id,
            timestamp
        )
    """)
    )
    conn.execute(sa.text("CREATE INDEX idx_pred_model_ts ON predictions(model_version_id, timestamp)"))
    conn.execute(sa.text("CREATE INDEX idx_pred_dataset ON predictions(dataset_version_id)"))
    conn.execute(sa.text("CREATE INDEX idx_pred_output_type ON predictions(output_type)"))

    # ─── 25. Deferred FK: strategy_versions → backtest_results ──────────
    # strategy_versions was created before backtest_results; FK added here.
    conn.execute(
        sa.text("""
        ALTER TABLE strategy_versions
            ADD CONSTRAINT fk_sv_validated_bindings
            FOREIGN KEY (validated_bindings_id) REFERENCES backtest_results(run_id)
    """)
    )


def downgrade() -> None:
    """Drop all Cadlag v1.1.0 tables in reverse FK dependency order."""
    conn = op.get_bind()

    # Remove deferred FK first so strategy_versions can be dropped later
    conn.execute(
        sa.text("""
        ALTER TABLE strategy_versions
            DROP CONSTRAINT IF EXISTS fk_sv_validated_bindings
    """)
    )

    # Drop tables in reverse creation order
    tables_in_reverse_order = [
        "predictions",
        "validation_reports",
        "fills",
        "orders",
        "backtest_results",
        "live_session_heartbeats",
        "live_sessions",
        "live_deployments",
        "pipeline_stage_logs",
        "pipeline_runs",
        "config_overrides",
        "audit_events",
        "experiment_artifacts",
        "experiment_metrics",
        "experiments",
        "label_set_versions",
        "label_set_definitions",
        "source_snapshots",
        "feature_set_versions",
        "feature_set_definitions",
        "dataset_ingestions",
        "dataset_versions",
        "datasets",
        "model_signatures",
        "model_artifacts",
        "strategy_versions",
        "risk_profiles",
    ]

    # Drop triggers and functions before the tables they reference
    conn.execute(sa.text("DROP TRIGGER IF EXISTS validate_model_versions ON strategy_versions"))
    conn.execute(sa.text("DROP TRIGGER IF EXISTS block_retired_model_referenced ON model_artifacts"))
    conn.execute(sa.text("DROP FUNCTION IF EXISTS trg_validate_model_versions()"))
    conn.execute(sa.text("DROP FUNCTION IF EXISTS trg_block_retired_model_referenced()"))

    for table in tables_in_reverse_order:
        conn.execute(sa.text(f"DROP TABLE IF EXISTS {table} CASCADE"))
