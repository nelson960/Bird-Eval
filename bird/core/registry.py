"""Eval registry — persistent storage for evaluation specifications.

Stores EvalSpec objects in SQLite with full versioning. Every update creates
a new version, preserving the complete history of evaluation definitions.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlmodel import Field as SQLField, Session, SQLModel, create_engine, select

from bird.core.config import get_config
from bird.core.models import EvalSpec, EvalStatus, CapabilityArea, SafetyCategory, EvalRun


# --- Database Models ---

class EvalSpecRecord(SQLModel, table=True):
    """SQLite table for eval specifications."""
    __tablename__ = "eval_specs"
    
    # Primary key is (id, version)
    pk: int | None = SQLField(default=None, primary_key=True)
    id: str = SQLField(index=True)
    name: str = SQLField(index=True)
    version: int
    
    # Store the full EvalSpec as JSON for flexibility
    spec_json: str  # Serialized EvalSpec
    
    # Queryable fields (denormalized from spec_json)
    review_status: str = "draft"
    owner: str = ""
    
    # Timestamps
    created_at: datetime = SQLField(default_factory=datetime.utcnow)
    updated_at: datetime = SQLField(default_factory=datetime.utcnow)
    
    # Tags stored as comma-separated for simple querying
    tags_str: str = ""


class EvalRunRecord(SQLModel, table=True):
    """SQLite table for eval run metadata (results stored separately)."""
    __tablename__ = "eval_runs"
    
    pk: int | None = SQLField(default=None, primary_key=True)
    id: str = SQLField(index=True)
    eval_spec_id: str = SQLField(index=True)
    system_label: str
    model_id: str
    status: str
    started_at: datetime = SQLField(default_factory=datetime.utcnow)
    completed_at: datetime | None = None
    result_json: str = "{}"  # Serialized aggregate results


class ModelConnectionRecord(SQLModel, table=True):
    """SQLite table for custom model connections."""
    __tablename__ = "model_connections"
    
    pk: int | None = SQLField(default=None, primary_key=True)
    id: str = SQLField(index=True)  # unique string id e.g. "openai-connection"
    name: str  # human-readable label e.g. "My GPT-4o Connection"
    provider: str  # openai, anthropic, google, ollama, custom
    api_key: str | None = None
    base_url: str | None = None
    models_csv: str = ""  # comma-separated list of models, if any, or cached list


# --- Registry ---

class EvalRegistry:
    """Persistent registry for evaluation specifications.
    
    All operations are atomic and versioned. The registry is the source of
    truth for what evaluations exist and their current state.
    """
    
    def __init__(self, database_url: str | None = None):
        if database_url is None:
            db_path = get_config().storage.resolved_database_path
            db_path.parent.mkdir(parents=True, exist_ok=True)
            database_url = f"sqlite:///{db_path}"
        
        self._engine = create_engine(database_url, echo=False)
        SQLModel.metadata.create_all(self._engine)
    
    def register(self, spec: EvalSpec) -> EvalSpec:
        """Register a new eval specification.
        
        Args:
            spec: The eval specification to register.
        
        Returns:
            The registered spec (with version set to 1).
        
        Raises:
            ValueError: If a spec with this name already exists.
        """
        with Session(self._engine) as session:
            # Check for name conflicts
            existing = session.exec(
                select(EvalSpecRecord).where(
                    EvalSpecRecord.name == spec.name
                )
            ).first()
            if existing:
                raise ValueError(
                    f"Eval spec with name '{spec.name}' already exists. "
                    f"Use update() to create a new version."
                )
            
            spec.version = 1
            spec.created_at = datetime.utcnow()
            spec.updated_at = spec.created_at
            
            record = EvalSpecRecord(
                id=spec.id,
                name=spec.name,
                version=spec.version,
                spec_json=spec.model_dump_json(),
                review_status=spec.review_status.value,
                owner=spec.owner,
                created_at=spec.created_at,
                updated_at=spec.updated_at,
                tags_str=",".join(spec.tags),
            )
            session.add(record)
            session.commit()
            return spec
    
    def get(self, name: str, version: int | None = None) -> EvalSpec:
        """Get an eval spec by name, optionally at a specific version.
        
        Args:
            name: The eval spec name.
            version: Specific version to retrieve. If None, returns latest.
        
        Returns:
            The eval specification.
        
        Raises:
            KeyError: If no spec with this name exists.
        """
        with Session(self._engine) as session:
            query = select(EvalSpecRecord).where(EvalSpecRecord.name == name)
            if version:
                query = query.where(EvalSpecRecord.version == version)
            else:
                query = query.order_by(EvalSpecRecord.version.desc())
            
            record = session.exec(query).first()
            if not record:
                version_str = f" version {version}" if version else ""
                raise KeyError(f"Eval spec '{name}'{version_str} not found.")
            return EvalSpec.model_validate_json(record.spec_json)
    
    def get_by_id(self, spec_id: str) -> EvalSpec:
        """Get the latest version of an eval spec by its unique ID."""
        with Session(self._engine) as session:
            record = session.exec(
                select(EvalSpecRecord)
                .where(EvalSpecRecord.id == spec_id)
                .order_by(EvalSpecRecord.version.desc())
            ).first()
            if not record:
                raise KeyError(f"Eval spec with ID '{spec_id}' not found.")
            return EvalSpec.model_validate_json(record.spec_json)
    
    def update(self, spec: EvalSpec) -> EvalSpec:
        """Create a new version of an existing eval spec.
        
        Args:
            spec: The updated eval spec.
        
        Returns:
            The updated spec (with incremented version).
        
        Raises:
            KeyError: If the spec name does not exist.
        """
        with Session(self._engine) as session:
            # Get latest version
            latest = session.exec(
                select(EvalSpecRecord)
                .where(EvalSpecRecord.name == spec.name)
                .order_by(EvalSpecRecord.version.desc())
            ).first()
            if not latest:
                raise KeyError(f"Cannot update non-existent eval spec '{spec.name}'.")
            
            spec.version = latest.version + 1
            spec.updated_at = datetime.utcnow()
            spec.created_at = latest.created_at  # Preserve original creation date
            
            record = EvalSpecRecord(
                id=spec.id,
                name=spec.name,
                version=spec.version,
                spec_json=spec.model_dump_json(),
                review_status=spec.review_status.value,
                owner=spec.owner,
                created_at=spec.created_at,
                updated_at=spec.updated_at,
                tags_str=",".join(spec.tags),
            )
            session.add(record)
            session.commit()
            return spec
    
    def list_specs(
        self,
        capability: CapabilityArea | None = None,
        risk: SafetyCategory | None = None,
        status: EvalStatus | None = None,
        tags: list[str] | None = None,
    ) -> list[EvalSpec]:
        """List current (latest version) eval specs matching filters."""
        with Session(self._engine) as session:
            all_records = session.exec(select(EvalSpecRecord)).all()
            
            # Group by ID to find latest versions
            latest_by_id: dict[str, EvalSpecRecord] = {}
            for rec in all_records:
                if rec.id not in latest_by_id or rec.version > latest_by_id[rec.id].version:
                    latest_by_id[rec.id] = rec
            
            specs = []
            for record in latest_by_id.values():
                spec = EvalSpec.model_validate_json(record.spec_json)
                
                # Apply filters
                if status and spec.review_status != status:
                    continue
                if capability and capability not in spec.capability_areas:
                    continue
                if risk and risk not in spec.risk_areas:
                    continue
                if tags:
                    if not all(t in spec.tags for t in tags):
                        continue
                        
                specs.append(spec)
                
            return specs
    
    def delete(self, name: str, version: int | None = None) -> int:
        """Delete an eval spec by name, optionally at a specific version.
        
        If version is None, deletes all versions of the spec.
        
        Returns:
            Number of versions deleted.
        """
        with Session(self._engine) as session:
            query = select(EvalSpecRecord).where(EvalSpecRecord.name == name)
            if version:
                query = query.where(EvalSpecRecord.version == version)
            
            records = session.exec(query).all()
            if not records:
                version_str = f" version {version}" if version else ""
                raise KeyError(f"Eval spec '{name}'{version_str} not found.")
            
            count = len(records)
            for record in records:
                session.delete(record)
            session.commit()
            return count
    
    def export_yaml(self, name: str, output_path: str | Path) -> Path:
        """Export an eval spec to YAML for human review."""
        import yaml as yaml_mod
        spec = self.get(name)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            yaml_mod.dump(spec.model_dump(mode="json"), f, default_flow_style=False, sort_keys=False)
        return output
    
    def import_yaml(self, input_path: str | Path) -> EvalSpec:
        """Import an eval spec from YAML."""
        import yaml as yaml_mod
        with open(input_path) as f:
            data = yaml_mod.safe_load(f)
        spec = EvalSpec.model_validate(data)
        try:
            return self.register(spec)
        except ValueError:
            return self.update(spec)

    def save_run(self, run: EvalRun) -> None:
        """Save or update an evaluation run in the SQLite database."""
        with Session(self._engine) as session:
            # Check if it already exists
            record = session.exec(
                select(EvalRunRecord).where(EvalRunRecord.id == run.id)
            ).first()
            
            # Serialize the full EvalRun using pydantic
            run_json = run.model_dump_json()
            
            if record:
                record.status = run.status.value
                record.completed_at = run.completed_at
                record.result_json = run_json
                record.system_label = run.system_under_test.system_label if run.system_under_test else "unknown"
                record.model_id = run.system_under_test.model_id if run.system_under_test else "unknown"
            else:
                record = EvalRunRecord(
                    id=run.id,
                    eval_spec_id=run.eval_spec_id,
                    system_label=run.system_under_test.system_label if run.system_under_test else "unknown",
                    model_id=run.system_under_test.model_id if run.system_under_test else "unknown",
                    status=run.status.value,
                    started_at=run.started_at or datetime.utcnow(),
                    completed_at=run.completed_at,
                    result_json=run_json
                )
                session.add(record)
            session.commit()

    def get_run(self, run_id: str) -> EvalRun | None:
        """Get an evaluation run from the database by run_id."""
        with Session(self._engine) as session:
            record = session.exec(
                select(EvalRunRecord).where(EvalRunRecord.id == run_id)
            ).first()
            if not record:
                return None
            try:
                return EvalRun.model_validate_json(record.result_json)
            except Exception:
                return None

    def list_runs(self) -> list[EvalRun]:
        """List all evaluation runs from the database."""
        with Session(self._engine) as session:
            records = session.exec(
                select(EvalRunRecord).order_by(EvalRunRecord.started_at.desc())
            ).all()
            runs = []
            for record in records:
                try:
                    runs.append(EvalRun.model_validate_json(record.result_json))
                except Exception:
                    pass
            return runs

    def save_connection(self, record: ModelConnectionRecord) -> None:
        """Save or update a model connection in the SQLite database."""
        with Session(self._engine) as session:
            existing = session.exec(
                select(ModelConnectionRecord).where(ModelConnectionRecord.id == record.id)
            ).first()
            if existing:
                existing.name = record.name
                existing.provider = record.provider
                existing.api_key = record.api_key
                existing.base_url = record.base_url
                existing.models_csv = record.models_csv
            else:
                session.add(record)
            session.commit()

    def get_connection(self, conn_id: str) -> ModelConnectionRecord | None:
        """Get a model connection from the database by conn_id."""
        with Session(self._engine) as session:
            return session.exec(
                select(ModelConnectionRecord).where(ModelConnectionRecord.id == conn_id)
            ).first()

    def list_connections(self) -> list[ModelConnectionRecord]:
        """List all model connections from the database."""
        with Session(self._engine) as session:
            return list(session.exec(select(ModelConnectionRecord)).all())

    def delete_connection(self, conn_id: str) -> bool:
        """Delete a model connection from the database."""
        with Session(self._engine) as session:
            conn = session.exec(
                select(ModelConnectionRecord).where(ModelConnectionRecord.id == conn_id)
            ).first()
            if conn:
                session.delete(conn)
                session.commit()
                return True
            return False
